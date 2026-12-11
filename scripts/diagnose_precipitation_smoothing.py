"""Measure missing fine-scale detail and separate input and rainfall-head errors.

Read-only checkpoints/data. Uses the four displayed 2019 weeks to diagnose
existing output, not to train or select new models.
"""

import argparse
import csv
import datetime as dt
import json
from contextlib import ExitStack
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as PolygonPath
import numpy as np
import torch
import torch.nn.functional as F
from netCDF4 import Dataset

from refine_downscaling.data import validate_checkpoint_manifest
from refine_downscaling.inference import precipitation_with_context
from refine_downscaling.model import REFINE, REFINEConfig
from refine_downscaling.stage2_data import Stage2FullFieldDataset
from refine_downscaling.transforms import forward_numpy, inverse_numpy, inverse_channels_numpy, transform_channels_numpy
from scripts.plot_selected_week_inference import WEEKS, digest


def load(values):
    return np.ma.asarray(values, dtype='f4').filled(np.nan)


def scope(lat, lon, geometry, border):
    xx, yy = np.meshgrid(lon, lat)
    points = np.column_stack([xx.ravel(), yy.ravel()])
    mask = np.zeros(len(points), bool)
    for feature in geometry['features']:
        g = feature['geometry']
        for polygon in (g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]):
            inside = PolygonPath(np.asarray(polygon[0])[:, :2]).contains_points(points)
            for hole in polygon[1:]:
                inside &= ~PolygonPath(np.asarray(hole)[:, :2]).contains_points(points)
            mask |= inside
    mask = mask.reshape(xx.shape)
    mask[:border] = False; mask[-border:] = False
    mask[:, :border] = False; mask[:, -border:] = False
    return mask


def subgrid(values):
    """Subtract the native aligned 5x5-cell mean, without interpolating."""
    h, w = values.shape
    blocks = values.astype('f8').reshape(h // 5, 5, w // 5, 5)
    complete = np.isfinite(blocks).all(axis=(1, 3))
    means = np.where(complete, np.nan_to_num(blocks).mean(axis=(1, 3)), np.nan)
    return values - means.repeat(5, axis=0).repeat(5, axis=1)


def measure(predicted, truth, mask):
    valid = mask & np.isfinite(predicted) & np.isfinite(truth)
    p, t = predicted[valid].astype('f8'), truth[valid].astype('f8')
    dp, dt = subgrid(predicted), subgrid(truth)
    detail_valid = valid & np.isfinite(dp) & np.isfinite(dt)
    a, b = dp[detail_valid], dt[detail_valid]
    pg, tg = [], []
    for axis in (0, 1):
        ok = (valid[1:, :] & valid[:-1, :]) if axis == 0 else (valid[:, 1:] & valid[:, :-1])
        pg.append(np.diff(predicted.astype('f8'), axis=axis)[ok])
        tg.append(np.diff(truth.astype('f8'), axis=axis)[ok])
    pgrad, tgrad = np.concatenate(pg), np.concatenate(tg)
    grad_p, grad_t = float(np.square(pgrad).sum()), float(np.square(tgrad).sum())
    detail_p, detail_t = float(np.square(a).sum()), float(np.square(b).sum())
    error = p - t
    return {'cells': len(p), 'mae': float(abs(error).mean()), 'rmse': float(np.sqrt(np.square(error).mean())),
            'bias': float(error.mean()), 'gradient_rms_ratio': float(np.sqrt(grad_p / grad_t)) if grad_t > 0 else None,
            'subgrid_rms_ratio': float(np.sqrt(detail_p / detail_t)) if detail_t > 0 else None,
            'subgrid_correlation': float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None,
            'prediction_p99': float(np.percentile(p, 99)), 'reference_p99': float(np.percentile(t, 99)),
            'gradient_prediction_sum_squares': grad_p, 'gradient_reference_sum_squares': grad_t,
            'detail_prediction_sum_squares': detail_p, 'detail_reference_sum_squares': detail_t}


def baseline(raw, config, specs, device):
    valid = np.isfinite(raw).all(axis=0)
    normalized = transform_channels_numpy(np.nan_to_num(raw), config.variable_names, specs)
    normalized *= valid[None]
    up = F.interpolate(torch.from_numpy(normalized)[None].to(device), scale_factor=5,
                       mode='bilinear', align_corners=False)[0].cpu().numpy()
    return inverse_channels_numpy(up, config.variable_names, specs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    data = Path('daymet/prepared') / args.run_dir.parent.name / 'stage2'
    checkpoint_path = Path(json.loads((args.run_dir / 'predicted_001deg.nc.json').read_text())['checkpoint'])
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = REFINEConfig.from_dict(checkpoint['model_config'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = REFINE(config).to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint['model'])
    assert config.precipitation_adapter
    rain = config.variable_names.index('prcp')
    dataset = Stage2FullFieldDataset(data, split='test', variable_names=config.variable_names)
    validate_checkpoint_manifest(checkpoint, dataset.manifest)
    specs = dataset.specs
    geometry = json.loads(Path('artifacts/tva_shape/tva_power_service_area.geojson').read_text())
    records, arrays, normalization = [], {}, {}
    for stage in ('stage1', 'stage2'):
        manifest = json.loads((data.parent / stage / 'manifest.json').read_text())
        normalization[stage] = manifest['transforms']['prcp']
    values = np.array([0, .1, 1, 10, 100, 200], dtype='f4')
    roundtrip = inverse_numpy(forward_numpy(values, specs['prcp']), specs['prcp'])
    np.testing.assert_allclose(roundtrip, values, atol=1e-4, rtol=1e-6)
    normalization['stage2_roundtrip_max_mm_day'] = float(abs(roundtrip - values).max())
    with ExitStack() as stack, torch.no_grad():
        pred1 = stack.enter_context(Dataset(args.run_dir / 'predicted_005deg.nc'))
        pred2 = stack.enter_context(Dataset(args.run_dir / 'predicted_001deg.nc'))
        lat, lon = np.asarray(pred2['lat'][:]), np.asarray(pred2['lon'][:])
        mask2 = scope(lat, lon, geometry, 55)
        mask1 = scope(np.asarray(pred1['lat'][:]), np.asarray(pred1['lon'][:]), geometry, 10)
        variables = list(config.variable_names)
        weekly_meta = json.loads((args.run_dir / 'weekly_statistics/plot_metadata.json').read_text())
        references = {v: stack.enter_context(Dataset(weekly_meta['reference_paths'][v])) for v in variables}
        day_lookup = {(int(year), int(doy)): i for i, (year, doy) in enumerate(dataset.time)}
        for start, end in WEEKS:
            lists = {name: [] for name in ('prediction', 'bilinear', 'truth', 'oracle', 'prediction5', 'truth5')}
            for offset in range(7):
                date = start + dt.timedelta(days=offset)
                day = day_lookup[(date.year, date.timetuple().tm_yday)]
                sample = dataset[day]
                coarse = np.stack([load(pred1[v][day]) for v in variables])
                prediction = np.stack([load(pred2[v][day]) for v in variables])
                truth = np.stack([load(references[v][v][day]) for v in variables])
                truth5 = sample['lr_raw'].numpy()
                bilinear = baseline(coarse, config, specs, device)
                dynamic, low, high, season = [sample[k][None].to(device)
                                             for k in ('lr', 'static_lr', 'static_hr', 'season')]
                # Run the same deployed rainfall path with reference 5km inputs.
                # The transformer is irrelevant to this adapter-only output.
                base = F.interpolate(dynamic, scale_factor=5, mode='bilinear', align_corners=False)
                terrain = model._terrain_features(low, high)
                features = torch.cat([base, terrain, season[:, :, None, None].expand(-1, -1, *base.shape[-2:])], dim=1)
                normalized = base[:, rain:rain+1] + model.precipitation_adapter(features)
                contextual = precipitation_with_context(model, dynamic, low, high, season)
                normalized[..., :5, :] = contextual[..., :5, :]; normalized[..., -5:, :] = contextual[..., -5:, :]
                normalized[..., :, :5] = contextual[..., :, :5]; normalized[..., :, -5:] = contextual[..., :, -5:]
                oracle = inverse_numpy(normalized[0, 0].cpu().numpy(), specs['prcp'])
                for key, value in [('prediction', prediction), ('bilinear', bilinear), ('truth', truth),
                                   ('oracle', oracle), ('prediction5', coarse), ('truth5', truth5)]:
                    lists[key].append(value)
                for i, variable in enumerate(variables):
                    for case, field in [('cascade', prediction[i]), ('bilinear_stage1', bilinear[i])]:
                        records.append({'period': date.isoformat(), 'aggregation': 'daily', 'stage': 2,
                                        'variable': variable, 'case': case, **measure(field, truth[i], mask2)})
                records.append({'period': date.isoformat(), 'aggregation': 'daily', 'stage': 2,
                                'variable': 'prcp', 'case': 'reference5_input', **measure(oracle, truth[rain], mask2)})
            means = {key: np.mean(np.stack(value).astype('f8'), axis=0).astype('f4') for key, value in lists.items()}
            for i, variable in enumerate(variables):
                for case, field in [('cascade', means['prediction'][i]), ('bilinear_stage1', means['bilinear'][i])]:
                    records.append({'period': start.isoformat(), 'aggregation': 'weekly', 'stage': 2,
                                    'variable': variable, 'case': case, **measure(field, means['truth'][i], mask2)})
                records.append({'period': start.isoformat(), 'aggregation': 'weekly', 'stage': 1,
                                'variable': variable, 'case': 'stage1', **measure(means['prediction5'][i], means['truth5'][i], mask1)})
            records.append({'period': start.isoformat(), 'aggregation': 'weekly', 'stage': 2,
                            'variable': 'prcp', 'case': 'reference5_input', **measure(means['oracle'], means['truth'][rain], mask2)})
            for key in ('prediction', 'bilinear', 'truth', 'oracle'):
                arrays[f'{start.isoformat()}_{key}_prcp'] = means[key] if key == 'oracle' else means[key][rain]
            print('Diagnosed week', start, flush=True)
        arrays.update(latitude=lat, longitude=lon, diagnostic_mask=mask2)
        np.savez_compressed(args.output_dir / 'weekly_fields.npz', **arrays)
    dataset.close()
    pooled = []
    for aggregation in ('daily', 'weekly'):
        groups = sorted({(r['stage'], r['variable'], r['case']) for r in records if r['aggregation'] == aggregation})
        for stage, variable, case in groups:
            rows = [r for r in records if (r['aggregation'], r['stage'], r['variable'], r['case']) == (aggregation, stage, variable, case)]
            pooled.append({'aggregation': aggregation, 'stage': stage, 'variable': variable, 'case': case,
                           'periods': len(rows),
                           'gradient_rms_ratio': float(np.sqrt(sum(r['gradient_prediction_sum_squares'] for r in rows) / sum(r['gradient_reference_sum_squares'] for r in rows))),
                           'subgrid_rms_ratio': float(np.sqrt(sum(r['detail_prediction_sum_squares'] for r in rows) / sum(r['detail_reference_sum_squares'] for r in rows))),
                           'mean_mae': float(np.mean([r['mae'] for r in rows])),
                           'mean_rmse': float(np.mean([r['rmse'] for r in rows]))})
    report = {'run_dir': str(args.run_dir), 'checkpoint': str(checkpoint_path),
              'checkpoint_sha256': digest(checkpoint_path), 'normalization': normalization,
              'rainfall_adapter_parameters': sum(p.numel() for p in model.precipitation_adapter.parameters()),
              'scope': 'TVA polygon on original grids, excluding outer 55 1km pixels / 10 5km pixels to avoid boundary effects',
              'metrics': {'gradient_rms_ratio': 'RMS adjacent-pixel increments, prediction/reference; 1 means matched sharpness',
                          'subgrid_rms_ratio': 'RMS deviations from aligned 5x5-cell means, prediction/reference',
                          'note': 'Sharpness alone is not accuracy; correlation and MAE/RMSE are also recorded.'},
              'pooled': pooled, 'records': records}
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    with (args.output_dir / 'detail_metrics.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    for axis, metric, title in zip(axes, ('gradient_rms_ratio', 'subgrid_rms_ratio'),
                                    ('Adjacent-pixel gradient amplitude', 'Within-5km spatial detail amplitude')):
        for j, case in enumerate(('bilinear_stage1', 'cascade')):
            ratios = [next(r[metric] for r in pooled if r['aggregation'] == 'weekly' and r['stage'] == 2 and r['variable'] == v and r['case'] == case)
                      for v in ('prcp', 'tmax', 'tmin')]
            axis.bar(np.arange(3) + (j-.5)*.32, ratios, width=.32, label=case.replace('_', ' '))
        axis.axhline(1, color='black', ls='--', lw=1, label='Reference')
        axis.set_xticks(np.arange(3), ['Precipitation', 'Tmax', 'Tmin'])
        axis.set_ylabel('Prediction / reference'); axis.set_title(title); axis.legend(fontsize=8)
    fig.suptitle('2019 four-week detail diagnostic · TVA interior')
    fig.savefig(args.output_dir / 'spatial_detail_comparison.png', dpi=180)
    plt.close(fig)
    print(json.dumps(pooled, indent=2), flush=True)


if __name__ == '__main__':
    main()
