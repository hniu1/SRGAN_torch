"""Plot annual daily-field mean and percentile maps for a REFINE cascade."""

import argparse
from functools import lru_cache
import hashlib
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter
import numpy as np
from netCDF4 import Dataset

from refine_downscaling.daymet_prepare import check_grid, read_dates, read_grid
from utility_plot_spatial_statistics import _boundary_features, _geometry_rings, _image_extent


def boundaries(axis):
    for filename, width in [('ne_50m_admin_0_countries.geojson', .6),
                            ('ne_50m_admin_1_states_provinces.geojson', .4)]:
        for feature in _boundary_features(filename):
            for ring in _geometry_rings(feature['geometry']):
                xy = np.asarray(ring)
                x = (xy[:, 0] + 180) % 360 - 180
                y = xy[:, 1]
                if x.max() < -91 or x.min() > -80 or y.max() < 32 or y.min() > 39:
                    continue
                axis.plot(x, y, color='#27323b', lw=width, alpha=.55)



def boundary_overlay_metadata(path):
    if path is None:
        return None
    return {'source': str(path.resolve()),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'mode': 'outline only; full plotted fields retained',
            'clip_to_boundary': False, 'line_color': '#111111',
            'linewidth_points': 1.3, 'halo_color': 'white', 'halo_linewidth_points': 2.7}


@lru_cache(maxsize=8)
def _tva_outline_rings(path):
    document = json.loads(path.read_text())
    features = document.get('features', []) if document.get('type') == 'FeatureCollection' else [document]
    rings = []
    for feature in features:
        geometry = feature.get('geometry', feature)
        if geometry.get('type') not in ('Polygon', 'MultiPolygon'):
            raise ValueError(f'Expected polygon TVA boundary: {path}')
        for ring in _geometry_rings(geometry):
            xy = np.asarray(ring, dtype=np.float64)
            if xy.ndim != 2 or xy.shape[1] < 2 or len(xy) < 4 or not np.isfinite(xy).all():
                raise ValueError(f'Invalid TVA polygon coordinates: {path}')
            rings.append(np.column_stack(((xy[:, 0] + 180) % 360 - 180, xy[:, 1])))
    if not rings:
        raise ValueError(f'No TVA polygon rings in {path}')
    return tuple(rings)


def add_tva_outline(axis, path):
    if path is None:
        return
    for xy in _tva_outline_rings(path):
        axis.plot(xy[:, 0], xy[:, 1], color='#111111', linewidth=1.3, zorder=2.5,
                  path_effects=[path_effects.Stroke(linewidth=2.7, foreground='white'),
                                path_effects.Normal()])


def render_statistic_maps(stats, variable, title, percentile, units, lat, lon, year,
                          output_stem, period='annual', field_limits=None, extra_note='', pdf_bundle=None,
                          difference_limits=None, tva_boundary=None):
    """Render two statistic rows with shared prediction/reference scales."""
    extent = _image_extent(lon, lat)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.4), layout='constrained')
    fig.suptitle(f'{year} {period} statistics · {title}\nREFINE 25 → 5 → 1 km cascade vs. Daymet 1 km',
                 fontsize=19, fontweight='semibold')
    details = {}
    for row, label in enumerate(('Mean', f'P{percentile:02d}')):
        predicted, truth = stats[row]
        difference = predicted - truth
        if variable == 'prcp':
            vmin, vmax = (2, 8) if row == 0 else (10, 45)
            limit = 2. if row == 0 else 5.
        else:
            limits = {'tmax': ((12, 28), (20, 40)),
                      'tmin': ((0, 18), (-16, 6))}
            vmin, vmax = limits[variable][row]
            limit = .5 if row == 0 else 1.
        if field_limits is not None:
            vmin, vmax = field_limits[row]
        if difference_limits is not None:
            limit = difference_limits[row]
        details[label] = {'field_color_limits': [vmin, vmax],
                          'difference_color_limits': [-limit, limit]}
        for column, (name, values) in enumerate(zip(('REFINE', 'Reference', 'REFINE − Reference'),
                                                  (predicted, truth, difference))):
            axis = axes[row, column]
            cmap = plt.get_cmap('RdBu_r' if column == 2 else ('YlGnBu' if variable == 'prcp' else 'RdYlBu_r')).copy()
            cmap.set_bad('#eeeeee')
            norm = TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit) if column == 2 else Normalize(vmin, vmax)
            image = axis.imshow(values, origin='lower', extent=extent, cmap=cmap, norm=norm,
                                interpolation='nearest', aspect=1 / np.cos(np.deg2rad(lat.mean())))
            boundaries(axis)
            axis.set_xlim(extent[:2]); axis.set_ylim(extent[2:])
            add_tva_outline(axis, tva_boundary)
            axis.set_title(f'{label} | {name}', pad=10, fontweight='semibold')
            axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{abs(x):g}°W'))
            axis.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{abs(y):g}°N'))
            axis.tick_params(labelsize=9)
            low, high = float(np.nanmin(values)), float(np.nanmax(values))
            axis.text(.015, .025, f'Full range: {low:.3g} to {high:.3g} {units}',
                      transform=axis.transAxes, fontsize=8,
                      bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none', 'pad': 3})
            details[label][name] = {'min': low, 'max': high}
            if column in (1, 2):
                colorbar = fig.colorbar(image, ax=list(axes[row, :2]) if column == 1 else axis,
                                        orientation='horizontal', shrink=.85, pad=.07, fraction=.055,
                                        label=units, extend='both')
                if column == 2:
                    colorbar.set_ticks(np.linspace(-limit, limit, 5))
    fig.supxlabel('Daily temporal statistics at each grid cell · Shared REFINE/reference color scales per row\n'
                  'Fixed, labeled color limits; saturated colors include values outside the displayed range.\n'
                  'Full data ranges are printed in every panel.' + (f'\n{extra_note}' if extra_note else ''), fontsize=10)
    for extension in ('png', 'pdf'):
        fig.savefig(output_stem.with_suffix(f'.{extension}'), dpi=220)
    if pdf_bundle is not None:
        pdf_bundle.savefig(fig)
    plt.close(fig)
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--year', type=int, default=2019)
    parser.add_argument('--statistics-file', type=Path, help='Reuse saved annual statistics for plot-only updates')
    parser.add_argument('--tva-boundary', type=Path, help='GeoJSON service-area outline; does not crop or mask fields')
    parser.add_argument('--variables', nargs='+', choices=['prcp', 'tmax', 'tmin'], default=['prcp', 'tmax', 'tmin'])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.titlesize': 13, 'savefig.facecolor': 'white'})
    metadata_path = args.output_dir / 'plot_metadata.json'
    saved = json.loads(metadata_path.read_text()).get('ranges', {}) if metadata_path.exists() else {}
    cached = np.load(args.statistics_file) if args.statistics_file else None
    with Dataset(args.predictions) as model:
        dates = read_dates(model)
        if len(dates) != 365 or any(date.year != args.year for date in dates):
            raise ValueError('Expected all 365 daily fields from the requested year')
        lat, lon = read_grid(model)
        extent = _image_extent(lon, lat)
        arrays = {'latitude': lat, 'longitude': lon}
        for variable, title, percentile, units in [
            ('prcp', 'Precipitation', 95, 'mm/day'),
            ('tmax', 'Maximum temperature', 95, '°C'),
            ('tmin', 'Minimum temperature', 5, '°C'),
        ]:
            if variable not in args.variables:
                continue
            reference_path = args.reference_root / '001deg' / variable / f'daymet_TVA_{variable}_{args.year}_001deg.nc'
            stats = np.full((2, 2, len(lat), len(lon)), np.nan, dtype=np.float32)
            if cached is not None:
                for row, label in enumerate(('mean', f'p{percentile:02d}')):
                    for column, source in enumerate(('refine', 'reference')):
                        stats[row, column] = cached[f'{variable}_{label}_{source}']
            else:
                with Dataset(reference_path) as reference:
                    check_grid(read_grid(reference), (lat, lon), variable)
                    if dates != read_dates(reference):
                        raise ValueError('Prediction/reference timestamps differ')
                    for row in range(0, len(lat), 24):
                        end = min(row + 24, len(lat))
                        predicted = np.asarray(np.ma.filled(model[variable][:, row:end], np.nan), dtype=np.float32)
                        truth = np.asarray(np.ma.filled(reference[variable][:, row:end], np.nan), dtype=np.float32)
                        if variable == 'prcp':
                            truth = np.maximum(truth, 0)
                        valid = np.isfinite(predicted) & np.isfinite(truth)
                        for column, values in enumerate((predicted, truth)):
                            values = np.where(valid, values, np.nan)
                            with warnings.catch_warnings():
                                warnings.simplefilter('ignore', RuntimeWarning)
                                stats[0, column, row:end] = np.nanmean(values, axis=0, dtype=np.float64)
                                stats[1, column, row:end] = np.nanpercentile(values, percentile, axis=0)
            details = render_statistic_maps(
                stats, variable, title, percentile, units, lat, lon, args.year,
                args.output_dir / f'{variable}_annual_{args.year}', tva_boundary=args.tva_boundary)
            for row, label in enumerate(('mean', f'p{percentile:02d}')):
                for source, values in [('refine', stats[row, 0]), ('reference', stats[row, 1]),
                                       ('difference', stats[row, 0] - stats[row, 1])]:
                    arrays[f'{variable}_{label}_{source}'] = values
            saved[variable] = details
            print(f'Saved {variable} annual maps', flush=True)
        if cached is None:
            np.savez_compressed(args.output_dir / f'annual_statistics_{args.year}.npz', **arrays)
        else:
            cached.close()
        metadata_path.write_text(json.dumps({
            'predictions': str(args.predictions), 'year': args.year, 'days': len(dates),
            'percentile_method': 'numpy linear; all daily values, including dry days',
            'mask': 'matched finite prediction/reference samples', 'ranges': saved,
            'tva_boundary_overlay': boundary_overlay_metadata(args.tva_boundary),
        }, indent=2) + '\n')


if __name__ == '__main__':
    main()
