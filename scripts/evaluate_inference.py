"""Score physical-unit inference NetCDF output against its Daymet reference."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from refine_downscaling.daymet_prepare import check_grid, read_dates, read_grid
from refine_downscaling.stage2_data import load_stage2_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare-predictions', type=Path,
                        help='Verify a rainfall boundary correction against an earlier inference file')
    parser.add_argument('--temperature-tolerance', type=float, default=1e-5,
                        help='Absolute Celsius tolerance for roundoff across independent GPU runs')
    parser.add_argument('--rainfall-boundary-width', type=int,
                        help='Expected changed rainfall edge width, including upstream cascade context')
    parser.add_argument('--allow-temperature-changes', '--allow-upstream-changes', action='store_true',
                        help='Report downstream differences when upstream inputs changed; skip identity requirements')
    parser.add_argument('--rainfall-absolute-tolerance', type=float, default=0.)
    parser.add_argument('--rainfall-relative-tolerance', type=float, default=0.)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = load_stage2_manifest(args.data_dir)
    suffix = manifest['source']['hr_suffix']
    root = Path(manifest['source']['data_root'])
    grid = tuple(np.load(args.data_dir / 'shared' / f'{axis}_hr.npy')
                 for axis in ('lat', 'lon'))
    report = {'predictions': str(args.predictions), 'data_dir': str(args.data_dir),
              'stage': manifest['stage'], 'metrics': {}}
    with ExitStack() as stack:
        predictions = stack.enter_context(Dataset(args.predictions))
        previous = stack.enter_context(Dataset(args.compare_predictions)) if args.compare_predictions else None
        dates = read_dates(predictions)
        check_grid(read_grid(predictions), grid, 'predictions')
        if previous is not None:
            if dates != read_dates(previous):
                raise ValueError('Previous predictions have different timestamps')
            check_grid(read_grid(previous), grid, 'previous predictions')
            report['compared_to'] = str(args.compare_predictions)
        report.update(days=len(dates), start_date=str(dates[0].date()),
                      end_date=str(dates[-1].date()))
        for variable in manifest['variables']:
            handles = {}
            totals = np.zeros(4, dtype=np.float64)
            prediction_min, prediction_max, reference_max = np.inf, -np.inf, -np.inf
            changed_count, interior_changed_count, max_change, beyond_tolerance_count = 0, 0, 0., 0
            max_interior_change, interior_beyond_tolerance_count = 0., 0
            border = args.rainfall_boundary_width or int(manifest['scale_factor']) // 2 + 3
            try:
                for index, date in enumerate(dates):
                    if date.year not in handles:
                        path = root / suffix / variable / f'daymet_TVA_{variable}_{date.year}_{suffix}.nc'
                        reference = Dataset(path)
                        handles[date.year] = (reference, {d: i for i, d in enumerate(read_dates(reference))})
                        check_grid(read_grid(reference), grid, str(path))
                        if reference[variable].units != predictions[variable].units:
                            # Prepared metadata canonicalizes the equivalent Celsius spelling.
                            assert (reference[variable].units, predictions[variable].units) in {
                                ('degrees C', 'degC'), ('degree_Celsius', 'degC')
                            }, 'Prediction/reference units differ'
                    reference, lookup = handles[date.year]
                    target = np.asarray(np.ma.filled(reference[variable][lookup[date]], np.nan), dtype=np.float64)
                    predicted = np.asarray(np.ma.filled(predictions[variable][index], np.nan), dtype=np.float64)
                    if variable == 'prcp':
                        target = np.maximum(target, 0)
                        if np.any(predicted < 0):
                            raise ValueError('Negative predicted precipitation')
                    valid = np.isfinite(target) & np.isfinite(predicted)
                    if not valid.any():
                        raise ValueError(f'No valid comparison pixels: {variable}, {date}')
                    error = predicted[valid] - target[valid]
                    totals += (error.size, np.abs(error).sum(), np.square(error).sum(), error.sum())
                    prediction_min = min(prediction_min, float(predicted[valid].min()))
                    prediction_max = max(prediction_max, float(predicted[valid].max()))
                    reference_max = max(reference_max, float(target[valid].max()))
                    if previous is not None:
                        old = np.asarray(np.ma.filled(previous[variable][index], np.nan), dtype=np.float64)
                        if not np.array_equal(np.isfinite(old), np.isfinite(predicted)):
                            raise ValueError(f'Prediction coverage changed for {variable}')
                        changed = np.isfinite(predicted) & (predicted != old)
                        changed_count += int(changed.sum())
                        interior_changed_count += int(changed[border:-border, border:-border].sum())
                        max_change = max(max_change, float(np.nanmax(np.abs(predicted - old))))
                        max_interior_change = max(max_interior_change, float(np.nanmax(np.abs(predicted - old)[border:-border, border:-border])))
                        if variable != 'prcp':
                            beyond = np.isfinite(predicted) & (np.abs(predicted - old) > args.temperature_tolerance)
                            beyond_tolerance_count += int(beyond.sum())
                            if beyond.any() and not args.allow_temperature_changes:
                                raise ValueError(f'Temperature output changed beyond GPU roundoff: {variable}, {date}')
                        if variable == 'prcp':
                            threshold = args.rainfall_absolute_tolerance + args.rainfall_relative_tolerance * np.abs(old)
                            beyond = np.isfinite(predicted) & (np.abs(predicted - old) > threshold)
                            interior_beyond_tolerance_count += int(beyond[border:-border, border:-border].sum())
                            if beyond[border:-border, border:-border].any() and not args.allow_temperature_changes:
                                raise ValueError(f'Rainfall changed outside the boundary strip beyond GPU roundoff: {date}')
                count, absolute, squared, signed = totals
                report['metrics'][variable] = {
                    'units': predictions[variable].units, 'valid_pixel_days': int(count),
                    'mae': float(absolute / count), 'rmse': float(np.sqrt(squared / count)),
                    'bias': float(signed / count),
                    'prediction_min': prediction_min, 'prediction_max': prediction_max,
                    'reference_max': reference_max,
                }
                if previous is not None:
                    report['metrics'][variable]['comparison_to_previous'] = {
                        'changed_pixel_days': changed_count,
                        'interior_changed_pixel_days': interior_changed_count,
                        'max_absolute_change': max_change,
                        'max_interior_absolute_change': max_interior_change,
                        'boundary_width_pixels': border,
                        'absolute_tolerance': args.temperature_tolerance if variable != 'prcp' else 0.,
                        'pixel_days_beyond_temperature_tolerance': beyond_tolerance_count,
                        'upstream_temperature_changes_allowed': args.allow_temperature_changes,
                        'rainfall_absolute_tolerance': args.rainfall_absolute_tolerance,
                        'rainfall_relative_tolerance': args.rainfall_relative_tolerance,
                        'interior_rainfall_pixel_days_beyond_tolerance': interior_beyond_tolerance_count,
                    }
            finally:
                for reference, _ in handles.values():
                    reference.close()
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
