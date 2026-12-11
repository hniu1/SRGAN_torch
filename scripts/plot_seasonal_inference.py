"""Plot calendar-year seasonal mean and percentile maps from daily inference."""

import argparse
import calendar
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from netCDF4 import Dataset

from refine_downscaling.daymet_prepare import check_grid, read_dates, read_grid
from scripts.plot_annual_inference import render_statistic_maps, boundary_overlay_metadata


SEASONS = {'DJF': (12, 1, 2), 'MAM': (3, 4, 5), 'JJA': (6, 7, 8), 'SON': (9, 10, 11)}
VARIABLES = [('prcp', 'Precipitation', 95, 'mm/day'),
             ('tmax', 'Maximum temperature', 95, '°C'),
             ('tmin', 'Minimum temperature', 5, '°C')]
# Identical field scales across seasons; wider than annual scales to include
# winter and summer temperatures. Difference scales match the annual figures.
FIELD_LIMITS = {'prcp': ((0, 12), (0, 60)),
                'tmax': ((0, 36), (5, 42)),
                'tmin': ((-10, 26), (-22, 24))}


def temporal_statistics(values, percentile):
    """Use vectorized percentiles for complete pixels; retain partial masks."""
    finite = np.isfinite(values)
    complete = finite.all(axis=0)
    partial = finite.any(axis=0) & ~complete
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.nanmean(values, axis=0, dtype=np.float64).astype(np.float32)
    extreme = np.full(values.shape[1:], np.nan, dtype=np.float32)
    if complete.any():
        extreme[complete] = np.percentile(values[:, complete], percentile, axis=0)
    if partial.any():
        extreme[partial] = np.nanpercentile(values[:, partial], percentile, axis=0)
    return mean, extreme


def replot_cached(args):
    """Regenerate selected figures without rereading daily inference fields."""
    metadata_path = args.output_dir / 'plot_metadata.json'
    metadata = json.loads(metadata_path.read_text())
    if metadata['year'] != args.year:
        raise ValueError('Cached statistics year differs from requested year')
    with np.load(args.statistics_file) as cached:
        lat, lon = cached['latitude'], cached['longitude']
        for variable, title, percentile, units in VARIABLES:
            if variable not in args.variables:
                continue
            with PdfPages(args.output_dir / f'{variable}_all_seasons_{args.year}.pdf') as bundle:
                for season in SEASONS:
                    stats = np.stack([
                        np.stack([cached[f'{variable}_{season}_{label}_{source}']
                                  for source in ('refine', 'reference')])
                        for label in ('mean', f'p{percentile:02d}')])
                    note = f"{metadata['seasons'][season]['days']} daily fields; all months from {args.year}."
                    if season == 'DJF':
                        note += f' DJF pools Jan–Feb and Dec {args.year}.'
                    metadata['ranges'][variable][season] = render_statistic_maps(
                        stats, variable, title, percentile, units, lat, lon, args.year,
                        args.output_dir / f'{variable}_{season}_{args.year}', period=season,
                        field_limits=FIELD_LIMITS[variable], extra_note=note, pdf_bundle=bundle,
                        difference_limits=(5., 10.) if variable == 'prcp' else None,
                        tva_boundary=args.tva_boundary)
                    print(f'Updated {variable} {season}', flush=True)
    metadata['tva_boundary_overlay'] = boundary_overlay_metadata(args.tva_boundary)
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--year', type=int, default=2019)
    parser.add_argument('--statistics-file', type=Path, help='Reuse saved seasonal statistics for plot-only updates')
    parser.add_argument('--tva-boundary', type=Path, help='GeoJSON service-area outline; does not crop or mask fields')
    parser.add_argument('--variables', nargs='+', choices=['prcp', 'tmax', 'tmin'], default=['prcp', 'tmax', 'tmin'])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.titlesize': 13, 'savefig.facecolor': 'white'})
    if args.statistics_file:
        replot_cached(args)
        return
    metadata = {'year': args.year, 'predictions': str(args.predictions),
                'season_convention': 'calendar-year months; DJF pools Jan, Feb and Dec of this same year',
                'percentile_method': 'numpy linear, temporal per pixel; includes dry days',
                'mask': 'matched finite REFINE/reference daily samples',
                'seasons': {}, 'ranges': {}, 'sample_checks': {}}
    with Dataset(args.predictions) as model:
        dates = read_dates(model)
        expected_days = 366 if calendar.isleap(args.year) else 365
        if len(dates) != expected_days or any(d.year != args.year for d in dates):
            raise ValueError('Expected the complete requested calendar year')
        if len({d.date() for d in dates}) != expected_days:
            raise ValueError('Expected one daily field per calendar date')
        lat, lon = read_grid(model)
        arrays = {'latitude': lat, 'longitude': lon}
        indices = {name: np.array([i for i, d in enumerate(dates) if d.month in months])
                   for name, months in SEASONS.items()}
        assert sum(len(index) for index in indices.values()) == expected_days
        for name, index in indices.items():
            metadata['seasons'][name] = {'months': list(SEASONS[name]), 'days': len(index),
                                        'dates': [dates[i].date().isoformat() for i in index]}
        for variable, title, percentile, units in VARIABLES:
            if variable not in args.variables:
                continue
            stats = {season: np.full((2, 2, len(lat), len(lon)), np.nan, dtype=np.float32)
                     for season in SEASONS}
            path = args.reference_root / '001deg' / variable / f'daymet_TVA_{variable}_{args.year}_001deg.nc'
            with Dataset(path) as reference:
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
                    for column, field in enumerate((predicted, truth)):
                        field = np.where(valid, field, np.nan)
                        for season, index in indices.items():
                            mean, extreme = temporal_statistics(field[index], percentile)
                            stats[season][0, column, row:end] = mean
                            stats[season][1, column, row:end] = extreme
                # Independently check the computed maps against direct daily
                # reads at an interior, mountainous, and edge grid cell.
                checks = 0
                for row, col in ((len(lat) // 2, len(lon) // 2), (400, 900), (1, 2)):
                    predicted = np.asarray(np.ma.filled(model[variable][:, row, col], np.nan), dtype=np.float32)
                    truth = np.asarray(np.ma.filled(reference[variable][:, row, col], np.nan), dtype=np.float32)
                    if variable == 'prcp':
                        truth = np.maximum(truth, 0)
                    valid = np.isfinite(predicted) & np.isfinite(truth)
                    for season, index in indices.items():
                        for column, field in enumerate((predicted, truth)):
                            values = np.where(valid, field, np.nan)[index]
                            expected = [np.nanmean(values, dtype=np.float64), np.nanpercentile(values, percentile)]
                            np.testing.assert_allclose(stats[season][:, column, row, col], expected,
                                                       atol=2e-5, rtol=1e-6, equal_nan=True)
                            checks += 1
                metadata['sample_checks'][variable] = {'passed': True, 'comparisons': checks}
            metadata['ranges'][variable] = {}
            with PdfPages(args.output_dir / f'{variable}_all_seasons_{args.year}.pdf') as bundle:
                for season, index in indices.items():
                    note = f'{len(index)} daily fields; all months from {args.year}.'
                    if season == 'DJF':
                        note += f' DJF pools Jan–Feb and Dec {args.year}.'
                    details = render_statistic_maps(
                        stats[season], variable, title, percentile, units, lat, lon, args.year,
                        args.output_dir / f'{variable}_{season}_{args.year}', period=season,
                        field_limits=FIELD_LIMITS[variable], extra_note=note, pdf_bundle=bundle,
                        difference_limits=(5., 10.) if variable == 'prcp' else None,
                        tva_boundary=args.tva_boundary)
                    metadata['ranges'][variable][season] = details
                    for row, label in enumerate(('mean', f'p{percentile:02d}')):
                        for source, values in [('refine', stats[season][row, 0]),
                                               ('reference', stats[season][row, 1]),
                                               ('difference', stats[season][row, 0] - stats[season][row, 1])]:
                            arrays[f'{variable}_{season}_{label}_{source}'] = values
                    print(f'Saved {variable} {season}: {len(index)} days', flush=True)
        np.savez_compressed(args.output_dir / f'seasonal_statistics_{args.year}.npz', **arrays)
    metadata['tva_boundary_overlay'] = boundary_overlay_metadata(args.tva_boundary)
    (args.output_dir / 'plot_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('All seasonal figures and direct-read checks completed.', flush=True)


if __name__ == '__main__':
    main()
