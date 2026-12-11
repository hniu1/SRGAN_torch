"""Package and validate a recovered rainfall head on all standard val patches."""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from refine_downscaling.data import validate_checkpoint_manifest
from refine_downscaling.losses import MultivariableLoss
from refine_downscaling.model import REFINE, REFINEConfig
from refine_downscaling.stage2_data import Stage2NetCDFPatchDataset
from refine_downscaling.transforms import inverse_torch, specs_from_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-checkpoint', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device('cuda')
    assert torch.cuda.is_available()
    source = torch.load(args.source_checkpoint, map_location='cpu', weights_only=False)
    adapter = torch.load(args.adapter, map_location='cpu', weights_only=False)
    assert adapter['kind'] == 'direct_adapter'
    assert Path(adapter['source_checkpoint']).resolve() == args.source_checkpoint.resolve()
    config = REFINEConfig.from_dict(source['model_config'])
    original = REFINE(config).to(device).eval()
    original.load_state_dict(source['model'])
    adapted_config = dataclasses.replace(config, precipitation_adapter=True)
    adapted = REFINE(adapted_config).to(device).eval()
    missing = adapted.load_state_dict(source['model'], strict=False)
    assert not missing.unexpected_keys
    assert all(k.startswith('precipitation_adapter.') for k in missing.missing_keys)
    adapted.precipitation_adapter.load_state_dict(adapter['adapter'])
    dataset = Stage2NetCDFPatchDataset(args.data_dir, 'val', random_patches=False, patches_per_day=4)
    validate_checkpoint_manifest(source, dataset.manifest)
    specs = specs_from_manifest(dataset.manifest)
    objective = MultivariableLoss(config.variable_names, specs, scale_factor=config.scale_factor).to(device)
    loader = DataLoader(dataset, batch_size=8, num_workers=2)
    channel = config.variable_names.index('prcp')
    temperature_channels = [i for i, name in enumerate(config.variable_names) if name in {'tmin', 'tmax'}]
    sums = {'source': {}, 'candidate': {}}
    physical = {name: {k: 0. for k in ['count', 'abs', 'square', 'bias', 'wet_count', 'wet_abs', 'heavy_count', 'heavy_abs']}
                for name in sums}
    batches = 0
    temperature_max_difference = 0.
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            predictions = {}
            for label, model in [('source', original), ('candidate', adapted)]:
                prediction = model(batch['lr'], batch['static_lr'], batch['static_hr'], batch['season'])
                predictions[label] = prediction
                _, components = objective(prediction, batch['target'], batch['lr'], batch['loss_mask'])
                for k, v in components.items():
                    sums[label][k] = sums[label].get(k, 0.) + float(v)
                rain = inverse_torch(prediction[:, channel:channel+1], specs['prcp']).clamp_min(0.)
                truth = inverse_torch(batch['target'][:, channel:channel+1], specs['prcp']).clamp_min(0.)
                mask = batch['loss_mask']
                error = rain-truth
                values = physical[label]
                values['count'] += float(mask.sum())
                values['abs'] += float((mask*error.abs()).sum())
                values['square'] += float((mask*error.square()).sum())
                values['bias'] += float((mask*error).sum())
                for kind, threshold in [('wet', 1.), ('heavy', 10.)]:
                    selected = mask*(truth >= threshold)
                    values[kind+'_count'] += float(selected.sum())
                    values[kind+'_abs'] += float((selected*error.abs()).sum())
            difference = (predictions['source'][:, temperature_channels]-predictions['candidate'][:, temperature_channels]).abs().max()
            temperature_max_difference = max(temperature_max_difference, float(difference))
            batches += 1
            if batches % 50 == 0:
                print(f'Validated {min(batches*8, len(dataset))}/{len(dataset)} patches; temperature difference={temperature_max_difference}', flush=True)
    metrics = {}
    for label, values in physical.items():
        count = max(values['count'], 1.)
        metrics[label] = {k: v/batches for k, v in sums[label].items()}
        metrics[label].update(mae_mm=values['abs']/count, rmse_mm=(values['square']/count)**.5,
                              bias_mm=values['bias']/count, valid_count=values['count'])
        for kind in ['wet', 'heavy']:
            metrics[label][kind+'_mae_mm'] = values[kind+'_abs']/max(values[kind+'_count'], 1.)
            metrics[label][kind+'_count'] = values[kind+'_count']
    passed = (temperature_max_difference == 0. and
              all(metrics['candidate'][k] < metrics['source'][k] for k in ['prcp_data', 'mae_mm', 'rmse_mm', 'total']))
    report = {'source_checkpoint': str(args.source_checkpoint), 'adapter': str(args.adapter),
              'data_dir': str(args.data_dir), 'split': 'val', 'patches': len(dataset),
              'days': len(dataset.time), 'patches_per_day': 4, 'batch_size': 8,
              'precision': 'FP32', 'temperature_max_difference': temperature_max_difference,
              'passed': passed, 'metrics': metrics, 'test_split_used': False,
              'adapter_selection_step': adapter['best_step']}
    (args.output_dir/'validation.json').write_text(json.dumps(report, indent=2)+'\n')
    if passed:
        torch.save({'model': adapted.cpu().state_dict(), 'model_config': adapted_config.to_dict(),
                    'variables': list(config.variable_names), 'data_manifest': dataset.manifest,
                    'epoch': 0, 'source_epoch': source['epoch'], 'source_checkpoint': str(args.source_checkpoint),
                    'adapter_selection_step': adapter['best_step'], 'best_validation': metrics['candidate']['total'],
                    'checkpoint_mode': 'inference or --init-model; no optimizer state'}, args.output_dir/'best.pt')
    dataset.close()
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise RuntimeError('Candidate did not pass full validation; no best.pt exported')


if __name__ == '__main__':
    main()
