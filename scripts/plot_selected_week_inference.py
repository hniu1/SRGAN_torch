"""Seven-day means for selected 2019 weeks on the saved native 1 km grid."""
import argparse
from contextlib import ExitStack
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter
import numpy as np
from netCDF4 import Dataset
from PIL import Image

from refine_downscaling.daymet_prepare import check_grid, read_dates, read_grid
from scripts.plot_annual_inference import boundaries, add_tva_outline, boundary_overlay_metadata
from utility_plot_spatial_statistics import _image_extent

VARIABLES = [('prcp', 'Precipitation', 'mm/day'), ('tmax', 'Maximum temperature', '°C'), ('tmin', 'Minimum temperature', '°C')]
WEEKS = [(dt.date(2019, month, 16), dt.date(2019, month, 22)) for month in (1, 4, 7, 11)]


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def week_name(start):
    return start.strftime('%Y_%m_16_22')


def render(predicted, truth, variable, title, units, lat, lon, start, end, limits, output, boundary, bundle, save_individual=True):
    extent = _image_extent(lon, lat)
    difference = predicted - truth
    limit = (10. if start == dt.date(2019, 7, 16) else 6.) if variable == 'prcp' else .5
    if variable == 'prcp':
        limits = (0., 25.)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), layout='constrained')
    fig.suptitle(f'{start:%B} 16–22, 2019 · Weekly mean {title.lower()}\nREFINE 25 → 5 → 1 km cascade vs. Daymet 1 km',
                 fontsize=18, fontweight='semibold')
    ranges = {'field_color_limits': list(limits), 'difference_color_limits': [-limit, limit]}
    for column, (label, values) in enumerate(zip(('REFINE', 'Reference', 'REFINE − Reference'), (predicted, truth, difference))):
        axis = axes[column]
        cmap = plt.get_cmap('RdBu_r' if column == 2 else ('YlGnBu' if variable == 'prcp' else 'RdYlBu_r')).copy()
        cmap.set_bad('#eeeeee')
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit) if column == 2 else Normalize(*limits)
        image = axis.imshow(values, origin='lower', extent=extent, cmap=cmap, norm=norm,
                            interpolation='nearest', aspect=1 / np.cos(np.deg2rad(lat.mean())))
        boundaries(axis)
        axis.set_xlim(extent[:2]); axis.set_ylim(extent[2:]); add_tva_outline(axis, boundary)
        axis.set_title(f'Weekly mean | {label}', pad=10, fontweight='semibold')
        axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{abs(x):g}°W'))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{abs(y):g}°N'))
        axis.tick_params(labelsize=9)
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        axis.text(.015, .975, f'Full range: {low:.3g} to {high:.3g} {units}', transform=axis.transAxes, fontsize=8, va='top',
                  bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none', 'pad': 3})
        ranges[label] = {'min': low, 'max': high}
        if column in (1, 2):
            colorbar = fig.colorbar(image, ax=list(axes[:2]) if column == 1 else axis,
                                    orientation='horizontal', shrink=.85, pad=.07, fraction=.055, label=units, extend='both')
            if column == 2:
                colorbar.set_ticks(np.linspace(-limit, limit, 5))
    stem = output / f'{variable}_{week_name(start)}'
    if save_individual:
        for extension in ('png', 'pdf'):
            fig.savefig(stem.with_suffix('.' + extension), dpi=220)
    bundle.savefig(fig); plt.close(fig)
    return ranges



def replot_weekly(args):
    """Refresh presentation only; never rewrite weekly data or summary CSV."""
    metadata_path = args.output_dir / 'plot_metadata.json'
    metadata = json.loads(metadata_path.read_text())
    data_path = args.output_dir / metadata['weekly_results']
    csv_path = args.output_dir / 'weekly_summary_2019.csv'
    before = {str(path): digest(path) for path in [data_path, csv_path]}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 13, 'savefig.facecolor': 'white'})
    with Dataset(data_path) as nc:
        lat, lon = read_grid(nc)
        assert len(nc.dimensions['time']) == 4
        assert [(w['start_date'], w['end_date']) for w in metadata['weeks']] == [(start.isoformat(), end.isoformat()) for start, end in WEEKS]
        for variable, title, units in VARIABLES:
            with PdfPages(args.output_dir / f'{variable}_selected_weeks_2019.pdf') as bundle:
                for index, (start, end) in enumerate(WEEKS):
                    p = np.asarray(np.ma.filled(nc[variable][index], np.nan), dtype='f4')
                    t = np.asarray(np.ma.filled(nc[variable + '_reference'][index], np.nan), dtype='f4')
                    old_limits = metadata['ranges'][variable][week_name(start)]['field_color_limits']
                    metadata['ranges'][variable][week_name(start)] = render(
                        p, t, variable, title, units, lat, lon, start, end, old_limits,
                        args.output_dir, args.tva_boundary, bundle)
                    print('Updated weekly plot', variable, start, end, flush=True)
    pngs = sorted(args.output_dir.glob('*.png')); pdfs = sorted(args.output_dir.glob('*.pdf'))
    assert len(pngs) == 12 and len(pdfs) == 15
    for path in pngs:
        with Image.open(path) as image: image.verify()
    for path in pdfs:
        content = path.read_bytes(); assert content.startswith(b'%PDF-')
        assert len(re.findall(rb'/Type\s*/Page\b', content)) == (4 if 'selected_weeks' in path.name else 1)
    for key, week in metadata['ranges']['prcp'].items():
        limit = 10. if key == '2019_07_16_22' else 6.
        assert week['field_color_limits'] == [0., 25.] and week['difference_color_limits'] == [-limit, limit]
    for path, expected in before.items(): assert digest(Path(path)) == expected, path
    metadata['presentation_update'] = {'precipitation_field_limits_mm_day': [0, 25],
        'precipitation_difference_limits_mm_day': [-6, 6],
        'precipitation_difference_limits_by_week_mm_day': {key: value['difference_color_limits'] for key,value in metadata['ranges']['prcp'].items()},
        'bottom_explanatory_text_removed': True,
        'weekly_results_and_summary_unchanged': True, 'preserved_data_sha256': before,
        'plot_script_sha256': digest(Path(__file__))}
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    print('Verified 27 updated exports, precipitation scales, and unchanged NetCDF/CSV results.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--tva-boundary', type=Path, required=True)
    parser.add_argument('--replot-only', action='store_true', help='Reuse weekly NetCDF results for presentation updates')
    args = parser.parse_args()
    if args.replot_only:
        replot_weekly(args)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_file = args.output_dir / 'weekly_means_2019_1km.nc'
    if output_file.exists():
        raise FileExistsError(f'Refusing to overwrite existing weekly results: {output_file}')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 13, 'savefig.facecolor': 'white'})
    metadata = {'year': 2019, 'aggregation': 'arithmetic mean of exactly seven daily values, inclusive dates',
                'precipitation_quantity': 'mean daily precipitation rate, mm/day; not seven-day accumulation',
                'temperature_quantity': 'mean of daily Tmax / mean of daily Tmin; not mean air temperature',
                'predictions': str(args.predictions.resolve()), 'source_prediction_sha256': digest(args.predictions),
                'native_grid': 'unchanged 0.01-degree latitude/longitude grid, nominal 1 km; no interpolation',
                'mask': 'all seven prediction/reference daily samples must be finite at a cell; no TVA polygon clipping',
                'tva_boundary_overlay': boundary_overlay_metadata(args.tva_boundary),
                'weeks': [], 'reference_paths': {}, 'ranges': {}, 'script_sha256': digest(Path(__file__))}
    arrays = {}; counts = {}; summary = []; spot_checks = 0
    with ExitStack() as stack:
        model = stack.enter_context(Dataset(args.predictions))
        model_dates = read_dates(model); lat, lon = read_grid(model)
        calendar_dates = [date.date() for date in model_dates]
        assert calendar_dates == [start + dt.timedelta(days=i) for start, end in WEEKS for i in range(7)]
        assert np.all(np.diff(lat) > 0) and np.all(np.diff(lon) > 0)
        np.testing.assert_allclose(np.diff(lat), .01, rtol=0, atol=1e-8)
        np.testing.assert_allclose(np.diff(lon), .01, rtol=0, atol=1e-8)
        metadata['grid_shape'] = [len(lat), len(lon)]
        selections = []
        for start, end in WEEKS:
            indices = np.array([i for i, date in enumerate(calendar_dates) if start <= date <= end])
            assert len(indices) == 7 and np.all(np.diff(indices) == 1)
            assert [calendar_dates[i] for i in indices] == [start + dt.timedelta(days=i) for i in range(7)]
            selections.append(slice(int(indices[0]), int(indices[-1]) + 1))
            metadata['weeks'].append({'start_date': start.isoformat(), 'end_date': end.isoformat(), 'days': 7,
                                      'dates': [calendar_dates[i].isoformat() for i in indices]})
        for variable, title, units in VARIABLES:
            reference_path = args.reference_root / '001deg' / variable / f'daymet_TVA_{variable}_2019_001deg.nc'
            reference = stack.enter_context(Dataset(reference_path))
            check_grid(read_grid(reference), (lat, lon), variable)
            assert read_dates(reference) == model_dates
            accepted = ('mm/day', 'mm/dy', 'mm d-1') if variable == 'prcp' else ('degC', 'degrees C', 'degree_Celsius', 'degrees_Celsius', 'C')
            assert model[variable].units in accepted and reference[variable].units in accepted
            metadata['reference_paths'][variable] = str(reference_path.resolve())
            for index, ((start, end), selection) in enumerate(zip(WEEKS, selections)):
                prediction = np.asarray(np.ma.filled(model[variable][selection], np.nan), dtype='f4')
                truth = np.asarray(np.ma.filled(reference[variable][selection], np.nan), dtype='f4')
                if variable == 'prcp':
                    truth = np.maximum(truth, 0)
                    assert (prediction[np.isfinite(prediction)] >= 0).all()
                paired = np.isfinite(prediction) & np.isfinite(truth)
                count = paired.sum(axis=0).astype('u1'); complete = count == 7
                assert complete.any()
                p = np.where(complete, np.where(paired, prediction, 0).sum(axis=0, dtype='f8') / 7, np.nan).astype('f4')
                t = np.where(complete, np.where(paired, truth, 0).sum(axis=0, dtype='f8') / 7, np.nan).astype('f4')
                arrays[index, variable, 'refine'] = p; arrays[index, variable, 'reference'] = t
                arrays[index, variable, 'difference'] = p - t; counts[index, variable] = count
                for row, col in [(len(lat)//2, len(lon)//2), (len(lat)//3, 2*len(lon)//3), (1, 2)]:
                    original_p = np.asarray(np.ma.filled(model[variable][selection, row, col], np.nan), dtype='f8')
                    original_t = np.asarray(np.ma.filled(reference[variable][selection, row, col], np.nan), dtype='f8')
                    if variable == 'prcp': original_t = np.maximum(original_t, 0)
                    valid = np.isfinite(original_p).all() and np.isfinite(original_t).all()
                    for field, direct in [(p, original_p), (t, original_t)]:
                        expected = direct.mean() if valid else np.nan
                        np.testing.assert_allclose(field[row, col], expected, rtol=1e-6, atol=2e-5, equal_nan=True)
                        spot_checks += 1
                weights = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], p.shape)[complete]
                pmean, tmean = np.average(p[complete], weights=weights), np.average(t[complete], weights=weights)
                error = p[complete].astype('f8') - t[complete]
                summary.append({'start_date': start.isoformat(), 'end_date': end.isoformat(), 'days': 7,
                                'variable': variable, 'units': 'mm/day' if variable == 'prcp' else 'degC',
                                'region': 'full plotted grid; cosine-latitude area means', 'matched_cells': int(complete.sum()),
                                'refine_area_mean': float(pmean), 'reference_area_mean': float(tmean),
                                'area_mean_bias': float(pmean-tmean), 'grid_cell_mae': float(np.abs(error).mean()),
                                'grid_cell_rmse': float(np.sqrt(np.square(error).mean()))})
                print('Averaged', variable, start, end, 'seven days;', int(complete.sum()), 'complete paired cells', flush=True)
    temporary = output_file.with_suffix('.partial.nc')
    with Dataset(temporary, 'w', format='NETCDF4') as nc:
        for name, size in [('time', 4), ('lat', len(lat)), ('lon', len(lon)), ('bnds', 2)]: nc.createDimension(name, size)
        nc.Conventions = 'CF-1.8'; nc.title = 'Selected 2019 weekly means on the native nominal 1 km grid'
        nc.source_predictions = str(args.predictions.resolve()); nc.source_prediction_sha256 = metadata['source_prediction_sha256']
        nc.week_definition = 'January, April, July, November 16–22 inclusive, seven days per period'
        nc.aggregation = metadata['aggregation']; nc.mask_policy = metadata['mask']; nc.no_spatial_regridding = 'true'
        time = nc.createVariable('time', 'f8', ('time',)); time.units = 'days since 2019-01-01 00:00:00'; time.calendar = 'standard'; time.standard_name = 'time'; time.bounds = 'time_bnds'
        bounds = nc.createVariable('time_bnds', 'f8', ('time', 'bnds'))
        bounds[:] = [[(start-dt.date(2019,1,1)).days, (end+dt.timedelta(days=1)-dt.date(2019,1,1)).days] for start, end in WEEKS]
        time[:] = np.asarray(bounds[:]).mean(axis=1)
        for name, values, unit, standard in [('lat', lat, 'degrees_north', 'latitude'), ('lon', lon, 'degrees_east', 'longitude')]:
            field = nc.createVariable(name, 'f8', (name,)); field[:] = values; field.units = unit; field.standard_name = standard
        for name, dates in [('week_start', [start.isoformat() for start,end in WEEKS]), ('week_end', [end.isoformat() for start,end in WEEKS])]:
            nc.createVariable(name, str, ('time',))[:] = np.array(dates, dtype=object)
        for variable, title, units in VARIABLES:
            for source in ['refine', 'reference', 'difference']:
                name = variable if source == 'refine' else variable + '_' + source
                field = nc.createVariable(name, 'f4', ('time','lat','lon'), zlib=True, complevel=4, shuffle=True,
                                          chunksizes=(1, min(128,len(lat)), min(256,len(lon))), fill_value=np.float32(np.nan))
                field.units = 'mm/day' if variable == 'prcp' else 'degC'; field.cell_methods = 'time: mean'
                field.long_name = f'Seven-day mean {title.lower()} — {source}'
                field.description = 'REFINE minus Daymet reference weekly means' if source == 'difference' else 'Arithmetic mean of the seven daily fields; dates inclusive'
                field[:] = np.stack([arrays[i,variable,source] for i in range(4)])
            count = nc.createVariable(variable + '_valid_days', 'u1', ('time','lat','lon'), zlib=True, complevel=4)
            count.long_name = 'Count of paired finite daily values'; count.units = '1'; count[:] = np.stack([counts[i,variable] for i in range(4)])
    temporary.replace(output_file)
    with Dataset(output_file) as nc:
        assert len(nc.dimensions['time']) == 4 and len(nc.dimensions['lat']) == len(lat) and len(nc.dimensions['lon']) == len(lon)
        assert np.all(np.diff(nc['time_bnds'][:],axis=1) == 7)
        for variable, _, _ in VARIABLES:
            for source in ['refine','reference','difference']:
                name = variable if source=='refine' else variable+'_'+source
                for index in range(4):
                    np.testing.assert_array_equal(np.ma.filled(nc[name][index],np.nan), arrays[index,variable,source])
    with (args.output_dir/'weekly_summary_2019.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    for variable, title, units in VARIABLES:
        low = min(float(np.nanmin(arrays[i,variable,source])) for i in range(4) for source in ['refine','reference'])
        high = max(float(np.nanmax(arrays[i,variable,source])) for i in range(4) for source in ['refine','reference'])
        low = 0. if variable=='prcp' else float(np.floor(low/5)*5)
        high = float(np.ceil(high/5)*5)
        if high <= low: high = low+5
        metadata['ranges'][variable] = {}
        with PdfPages(args.output_dir/f'{variable}_selected_weeks_2019.pdf') as bundle:
            for index,(start,end) in enumerate(WEEKS):
                metadata['ranges'][variable][week_name(start)] = render(arrays[index,variable,'refine'],arrays[index,variable,'reference'],
                    variable,title,units,lat,lon,start,end,(low,high),args.output_dir,args.tva_boundary,bundle)
                print('Saved',variable,start,end,'weekly mean comparison',flush=True)
    pngs = sorted(args.output_dir.glob('*.png')); pdfs = sorted(args.output_dir.glob('*.pdf'))
    assert len(pngs)==12 and len(pdfs)==15
    for path in pngs:
        with Image.open(path) as image: image.verify()
    for path in pdfs:
        content = path.read_bytes(); assert content.startswith(b'%PDF-')
        assert len(re.findall(rb'/Type\s*/Page\b',content))==(4 if 'selected_weeks' in path.name else 1)
    assert spot_checks==72
    metadata.update({'complete':True,'direct_daily_mean_spot_checks':spot_checks,'weekly_results':output_file.name,
                     'png_figures':len(pngs),'pdf_exports':len(pdfs),'files':[p.name for p in [output_file,args.output_dir/'weekly_summary_2019.csv',*pngs,*pdfs]]})
    (args.output_dir/'plot_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('Complete: four weeks, 12 mean fields with reference/difference, native-grid NetCDF, 12 PNGs, 15 PDFs, 72 direct daily checks.',flush=True)


if __name__=='__main__':main()
