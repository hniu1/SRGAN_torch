"""TVA weekly native 25km inputs with references or saved REFINE predictions."""

import argparse
import csv
import datetime as dt
import json
import re
from contextlib import ExitStack
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.path import Path as PolygonPath
from matplotlib.patches import PathPatch
from matplotlib.ticker import FuncFormatter
import numpy as np
from netCDF4 import Dataset, date2num
from PIL import Image

from refine_downscaling.daymet_prepare import read_dates, read_grid
from scripts.plot_selected_week_inference import VARIABLES, WEEKS, digest, week_name
from scripts.plot_annual_inference import boundaries, add_tva_outline
from utility_plot_spatial_statistics import _image_extent


def polygon_geometry(geo, lat, lon):
    xx, yy = np.meshgrid(lon, lat)
    points = np.column_stack([xx.ravel(), yy.ravel()])
    mask, paths = np.zeros(len(points), bool), []
    for feature in geo['features']:
        geometry = feature['geometry']
        if geometry['type'] not in ('Polygon', 'MultiPolygon'):
            raise ValueError(geometry['type'])
        for polygon in (geometry['coordinates'] if geometry['type'] == 'MultiPolygon' else [geometry['coordinates']]):
            inside = PolygonPath(np.asarray(polygon[0])[:, :2]).contains_points(points)
            for hole in polygon[1:]:
                inside &= ~PolygonPath(np.asarray(hole)[:, :2]).contains_points(points)
            mask |= inside
            for index, ring in enumerate(polygon):
                xy = np.array(ring, dtype=float)[:, :2]
                if not np.array_equal(xy[0], xy[-1]):
                    xy = np.vstack([xy, xy[0]])
                area = np.sum(xy[:-1, 0] * xy[1:, 1] - xy[1:, 0] * xy[:-1, 1])
                if (area > 0) != (index == 0):
                    xy = xy[::-1]
                codes = np.full(len(xy), PolygonPath.LINETO, dtype=np.uint8)
                codes[0], codes[-1] = PolygonPath.MOVETO, PolygonPath.CLOSEPOLY
                paths.append(PolygonPath(xy, codes))
    return mask.reshape(xx.shape), PolygonPath.make_compound_path(*paths)


def render(fields, grids, clips, variable, title, units, start, end, limits, output, boundary, bundle, bounds):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), layout='constrained')
    product_title = 'Native-grid input and REFINE inference' if any('inference' in p for p in fields) else 'Native-grid inputs and references'
    fig.suptitle(f'{start:%B} 16–22, 2019 · Weekly mean {title.lower()}\n'
                 f'{product_title} · TVA service area', fontsize=18, fontweight='semibold')
    ranges = {'field_color_limits': list(limits)}
    for axis, product in zip(axes, fields):
        values = fields[product]
        lat, lon = grids[product]
        cmap = plt.get_cmap('YlGnBu' if variable == 'prcp' else 'RdYlBu_r').copy()
        cmap.set_bad('white')
        image = axis.imshow(values, origin='lower', extent=_image_extent(lon, lat),
                            interpolation='nearest', aspect=1 / np.cos(np.deg2rad(lat.mean())),
                            cmap=cmap, norm=Normalize(*limits))
        clip = PathPatch(clips[product], transform=axis.transData)
        image.set_clip_path(clip)
        nlines = len(axis.lines)
        boundaries(axis)
        for line in axis.lines[nlines:]:
            line.set_clip_path(clip)
        axis.set_xlim(bounds['west'], bounds['east'])
        axis.set_ylim(bounds['south'], bounds['north'])
        add_tva_outline(axis, boundary)
        axis.set_title(product, fontsize=14, fontweight='semibold', pad=10)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{abs(x):g}°W'))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{abs(y):g}°N'))
        axis.tick_params(labelsize=9)
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        axis.text(.015, .975, f'TVA range: {low:.3g} to {high:.3g} {units}', va='top',
                  transform=axis.transAxes, fontsize=8,
                  bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none', 'pad': 3})
        ranges[product] = {'min': low, 'max': high}
    fig.colorbar(image, ax=list(axes), orientation='horizontal', pad=.07, shrink=.65,
                 fraction=.055, label=units, extend='both')
    stem = output / f'{variable}_{week_name(start)}'
    for extension in ('png', 'pdf'):
        fig.savefig(stem.with_suffix('.' + extension), dpi=220)
    bundle.savefig(fig, dpi=220)
    plt.close(fig)
    return ranges


def write_weekly(path, product, lat, lon, mask, means, counts, sources):
    with Dataset(path, 'w') as nc:
        nc.createDimension('time', len(WEEKS))
        nc.createDimension('lat', len(lat)); nc.createDimension('lon', len(lon))
        nc.createDimension('nv', 2)
        time = nc.createVariable('time', 'f8', ('time',))
        time.units, time.calendar = 'days since 2019-01-01', 'proleptic_gregorian'
        time.bounds = 'time_bounds'
        time[:] = date2num([dt.datetime.combine(start + dt.timedelta(days=3), dt.time(12))
                           for start, _ in WEEKS], time.units, time.calendar)
        time_bounds = nc.createVariable('time_bounds', 'f8', ('time', 'nv'))
        time_bounds[:] = date2num([[dt.datetime.combine(start, dt.time()),
                                   dt.datetime.combine(end + dt.timedelta(days=1), dt.time())]
                                  for start, end in WEEKS], time.units, time.calendar)
        for name, values, units in [('lat', lat, 'degrees_north'), ('lon', lon, 'degrees_east')]:
            v = nc.createVariable(name, 'f8', (name,)); v[:] = values; v.units = units
            v.standard_name = 'latitude' if name == 'lat' else 'longitude'
        nc.createVariable('tva_mask', 'u1', ('lat', 'lon'))[:] = mask.astype('u1')
        for variable, title, _ in VARIABLES:
            v = nc.createVariable(variable, 'f4', ('time', 'lat', 'lon'), fill_value=np.nan,
                                  zlib=True, complevel=4)
            v[:] = means[variable]
            v.units = 'mm/day' if variable == 'prcp' else 'degC'
            v.long_name = f'Weekly mean daily {title.lower()}'
            v.cell_methods = 'time: mean (interval: 1 day)'
            v.source_file = str(sources[variable])
            c = nc.createVariable(variable + '_valid_days', 'u1', ('time', 'lat', 'lon'))
            c[:] = counts[variable]
            c.long_name = 'Number of finite daily values inside TVA; weekly means require seven'
        nc.product = product
        nc.aggregation = 'Arithmetic mean of exactly seven daily fields, inclusive dates; prcp is mm/day, not weekly total'
        nc.spatial_processing = 'Native cell crop and TVA center mask only; no interpolation'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--downscaled-products', choices=['reference', 'inference'], default='reference')
    args = parser.parse_args()
    old_meta_path = args.run_dir / 'weekly_statistics_tva_masked/plot_metadata.json'
    old = json.loads(old_meta_path.read_text())
    boundary = Path(old['boundary'])
    bounds = old['bounds']
    selected = args.run_dir / 'selected_inputs'
    expanded = Path(json.loads((selected / 'selected_dates.json').read_text())['source'])
    products = [('25 km input', '025deg', selected), ('5 km reference', '005deg', expanded),
                ('1 km reference', '001deg', selected)]
    if args.downscaled_products == 'inference':
        products = [('25 km input', '025deg', selected), ('5 km inference', '005deg', args.run_dir),
                    ('1 km inference', '001deg', args.run_dir)]
    assert [(w['start_date'], w['end_date']) for w in old['weeks']] == [(s.isoformat(), e.isoformat()) for s, e in WEEKS]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 13,
                         'savefig.facecolor': 'white'})
    geo = json.loads(boundary.read_text())
    before = {str(p): digest(p) for p in (old_meta_path, boundary, Path(old['source_weekly_file']))}
    metadata = {'weeks': old['weeks'], 'bounds': bounds, 'boundary': str(boundary),
                'boundary_sha256': digest(boundary), 'aggregation': 'Seven-day arithmetic mean; all seven days must be finite',
                'precipitation_units': 'mm/day, not seven-day total',
                'mask_policy': old['mask_policy'], 'outside_tva': 'white', 'no_interpolation': True,
                'products': {}, 'ranges': {}, 'source_files_unchanged': False,
                'downscaled_products': args.downscaled_products}
    grids, clips, weekly, summary = {}, {}, {}, []
    with ExitStack() as stack:
        previous_weekly = stack.enter_context(Dataset(old['source_weekly_file']))
        for product, resolution, root in products:
            means, counts, sources = {}, {}, {}
            for variable, _, _ in VARIABLES:
                path = (root / f'predicted_{resolution}.nc' if 'inference' in product else
                        root / resolution / variable / f'daymet_TVA_{variable}_2019_{resolution}.nc')
                if str(path) not in before:
                    before[str(path)] = digest(path)
                sources[variable] = path.resolve()
                with Dataset(path) as nc:
                    dates = [date.date() for date in read_dates(nc)]
                    full_lat, full_lon = read_grid(nc)
                    iy = np.flatnonzero((full_lat >= bounds['south']) & (full_lat <= bounds['north']))
                    ix = np.flatnonzero((full_lon >= bounds['west']) & (full_lon <= bounds['east']))
                    assert len(iy) and len(ix) and np.all(np.diff(iy) == 1) and np.all(np.diff(ix) == 1)
                    lat, lon = full_lat[iy], full_lon[ix]
                    if product not in grids:
                        grids[product] = (lat, lon)
                        mask, clips[product] = polygon_geometry(geo, lat, lon)
                    else:
                        np.testing.assert_array_equal(lat, grids[product][0])
                        np.testing.assert_array_equal(lon, grids[product][1])
                    assert nc[variable].dimensions == ('time', 'lat', 'lon')
                    accepted = ('mm/day', 'mm/dy', 'mm d-1') if variable == 'prcp' else ('degC', 'degrees C', 'degree_Celsius', 'degrees_Celsius', 'C')
                    assert nc[variable].units in accepted
                    means[variable] = np.full((4, len(lat), len(lon)), np.nan, dtype='f4')
                    counts[variable] = np.zeros((4, len(lat), len(lon)), dtype='u1')
                    for index, (start, end) in enumerate(WEEKS):
                        expected = [start + dt.timedelta(days=d) for d in range(7)]
                        take = np.array([dates.index(d) for d in expected])
                        assert [dates[i] for i in take] == expected
                        daily = np.ma.asarray(nc[variable][take, iy[0]:iy[-1]+1, ix[0]:ix[-1]+1], dtype='f8').filled(np.nan)
                        if variable == 'prcp':
                            assert not (daily[np.isfinite(daily)] < 0).any()
                        n = np.isfinite(daily).sum(axis=0)
                        valid = mask & (n == 7)
                        values = np.where(valid, np.nansum(daily, axis=0) / 7., np.nan).astype('f4')
                        means[variable][index] = values
                        counts[variable][index] = np.where(mask, n, 0).astype('u1')
                        assert valid.any() and np.isnan(values[~mask]).all()
                        for row, col in np.argwhere(valid)[np.linspace(0, int(valid.sum())-1, 3).astype(int)]:
                            direct = np.ma.asarray(nc[variable][take, int(iy[row]), int(ix[col])], dtype='f8').filled(np.nan)
                            np.testing.assert_allclose(values[row, col], direct.mean(), rtol=1e-6, atol=2e-5)
                        if resolution == '001deg':
                            np.testing.assert_array_equal(lat, previous_weekly['lat'][:])
                            np.testing.assert_array_equal(lon, previous_weekly['lon'][:])
                            old_name = variable if args.downscaled_products == 'inference' else variable + '_reference'
                            old_values = np.ma.asarray(previous_weekly[old_name][index], dtype='f4').filled(np.nan)
                            np.testing.assert_array_equal(values[mask], old_values[mask])
                        weights = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], mask.shape)[valid]
                        summary.append({'product': product, 'resolution': resolution, 'variable': variable,
                                        'start_date': start.isoformat(), 'end_date': end.isoformat(), 'days': 7,
                                        'units': 'mm/day' if variable == 'prcp' else 'degC',
                                        'valid_tva_cells': int(valid.sum()), 'min': float(values[valid].min()),
                                        'max': float(values[valid].max()),
                                        'cosine_latitude_weighted_mean': float(np.average(values[valid], weights=weights))})
                print('Prepared', product, variable, flush=True)
            role = 'inference' if 'inference' in product else ('input' if resolution == '025deg' else 'reference')
            filename = f'weekly_means_2019_{resolution}_{role}_tva_masked.nc'
            write_weekly(args.output_dir / filename, product, lat, lon, mask, means, counts, sources)
            with Dataset(args.output_dir / filename) as check:
                for variable, _, _ in VARIABLES:
                    np.testing.assert_array_equal(np.ma.asarray(check[variable][:]).filled(np.nan), means[variable])
            weekly[product] = means
            metadata['products'][product] = {'resolution': resolution, 'grid_shape': list(mask.shape),
                                             'tva_cells': int(mask.sum()), 'weekly_netcdf': filename,
                                             'sources': {v: str(p) for v, p in sources.items()}}
            if role == 'inference':
                sidecar = args.run_dir / f'predicted_{resolution}.nc.json'
                before[str(sidecar)] = digest(sidecar)
                record = json.loads(sidecar.read_text())
                metadata['products'][product]['checkpoint'] = record['checkpoint']
                metadata['products'][product]['inference_record'] = str(sidecar.resolve())
        for variable, title, units in VARIABLES:
            metadata['ranges'][variable] = {}
            with PdfPages(args.output_dir / f'{variable}_selected_weeks_2019.pdf') as bundle:
                for index, (start, end) in enumerate(WEEKS):
                    fields = {product: weekly[product][variable][index] for product, _, _ in products}
                    limits = old['ranges'][variable][week_name(start)]['field_color_limits']
                    metadata['ranges'][variable][week_name(start)] = render(
                        fields, grids, clips, variable, title, units, start, end, limits,
                        args.output_dir, boundary, bundle, bounds)
                    print('Saved comparison', variable, start, flush=True)
    with (args.output_dir / 'weekly_summary_2019.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    pngs, pdfs = sorted(args.output_dir.glob('*.png')), sorted(args.output_dir.glob('*.pdf'))
    assert len(pngs) == 12 and len(pdfs) == 15
    for path in pngs:
        with Image.open(path) as image:
            image.verify()
    for path in pdfs:
        assert len(re.findall(rb'/Type\s*/Page\b', path.read_bytes())) == (4 if 'selected_weeks' in path.name else 1)
    for path, sha in before.items():
        assert digest(Path(path)) == sha, path
    metadata.update(complete=True, source_files_unchanged=True, source_sha256=before,
                    png_figures=12, pdf_exports=15, weekly_netcdf_products=3,
                    direct_point_checks=108,
                    **{f'one_km_{args.downscaled_products}_matches_existing_weekly_products': True})
    (args.output_dir / 'plot_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('COMPLETE: 12 native-grid TVA weekly comparisons, 3 NetCDF products, 15 PDFs.', flush=True)


if __name__ == '__main__':
    main()
