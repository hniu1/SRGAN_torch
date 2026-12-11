"""Compare precipitation recovery heads on cached, frozen Stage 2 features.

Training uses train only; checkpoint selection uses fixed validation patches.
An additional validation subset is evaluated once after selection. No test
years are read. The output is an experimental adapter, not a deployed model.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

from refine_downscaling.data import validate_checkpoint_manifest
from refine_downscaling.losses import MultivariableLoss
from refine_downscaling.model import DirectPrecipitationAdapter, REFINE, REFINEConfig, VariableDecoder
from refine_downscaling.stage2_data import Stage2NetCDFPatchDataset
from refine_downscaling.transforms import inverse_torch, specs_from_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--steps', type=int, default=2000)
    args = parser.parse_args()
    if args.samples < 16 or args.samples % 16 or args.steps < 100:
        parser.error('--samples must be a positive multiple of 16 and --steps >= 100')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    device = torch.device('cuda')
    assert torch.cuda.is_available()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = REFINEConfig.from_dict(checkpoint['model_config'])
    model = REFINE(config).to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint['model'])
    channel = config.variable_names.index('prcp')
    captured = []
    hook = model.decoders[channel].register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach()))
    cache = {}
    indices = {}
    manifest = None
    for split, partition in [('train', 'train'), ('val', 'selection'), ('val', 'confirmation')]:
        dataset = Stage2NetCDFPatchDataset(args.data_dir, split, random_patches=False, patches_per_day=16)
        manifest = dataset.manifest
        validate_checkpoint_manifest(checkpoint, manifest)
        # Disjoint dates between the two validation subsets.
        offset = 1 if partition == 'confirmation' else 0
        days = np.linspace(0, len(dataset.time)-2, args.samples, dtype=int) + offset
        indices[partition] = [int(day*16 + i%16) for i, day in enumerate(days)]
        samples = []
        for start in range(0, args.samples, 4):
            batch = {k: v.to(device) for k, v in default_collate(
                [dataset[i] for i in indices[partition][start:start+4]]).items()}
            with torch.no_grad():
                original = model(batch['lr'], batch['static_lr'], batch['static_hr'], batch['season'])
                baseline = F.interpolate(batch['lr'], scale_factor=5, mode='bilinear', align_corners=False)
                terrain = model._terrain_features(batch['static_lr'], batch['static_hr'])
                season = batch['season'][:, :, None, None].expand(-1, -1, *baseline.shape[-2:])
                direct = torch.cat([baseline, terrain, season], dim=1)
            features = captured.pop()
            for i in range(len(original)):
                samples.append({'features': features[i], 'direct': direct[i],
                                'baseline': baseline[i, channel:channel+1],
                                'original': original[i, channel:channel+1],
                                'target': batch['target'][i, channel:channel+1],
                                'lr': batch['lr'][i, channel:channel+1],
                                'mask': batch['loss_mask'][i]})
            if start % 64 == 0:
                print(f'Cached {partition}: {start+len(original)}/{args.samples}', flush=True)
        cache[partition] = default_collate(samples)
        dataset.close()
    hook.remove()
    del model
    specs = specs_from_manifest(manifest)
    objective = MultivariableLoss(['prcp'], specs, scale_factor=5).to(device)

    def evaluate(head, partition, feature_key, initial=False, baseline=False):
        total = {}
        sums = {k: 0. for k in ['count', 'absolute', 'squared', 'bias', 'wet_count', 'wet_absolute',
                               'heavy_count', 'heavy_absolute', 'correction_squared']}
        with torch.no_grad():
            for start in range(0, args.samples, 16):
                batch = {k: v[start:start+16] for k, v in cache[partition].items()}
                prediction = batch['original'] if initial else batch['baseline']
                if not initial and not baseline:
                    prediction = prediction + head(batch[feature_key])
                _, components = objective(prediction, batch['target'], batch['lr'], batch['mask'])
                for k, v in components.items():
                    total[k] = total.get(k, 0.) + float(v)
                raw_pred = inverse_torch(prediction, specs['prcp']).clamp_min(0.)
                raw_true = inverse_torch(batch['target'], specs['prcp']).clamp_min(0.)
                error = raw_pred-raw_true
                mask = batch['mask']
                sums['count'] += float(mask.sum())
                sums['absolute'] += float((error.abs()*mask).sum())
                sums['squared'] += float((error.square()*mask).sum())
                sums['bias'] += float((error*mask).sum())
                sums['correction_squared'] += float(((prediction-batch['baseline']).square()*mask).sum())
                for label, threshold in [('wet', 1.), ('heavy', 10.)]:
                    selected = mask*(raw_true >= threshold)
                    sums[f'{label}_count'] += float(selected.sum())
                    sums[f'{label}_absolute'] += float((error.abs()*selected).sum())
        total = {k: v/(args.samples/16) for k, v in total.items()}
        count = max(sums['count'], 1.)
        total.update(mae_mm=sums['absolute']/count, rmse_mm=(sums['squared']/count)**.5,
                     bias_mm=sums['bias']/count, correction_rms=(sums['correction_squared']/count)**.5,
                     valid_count=sums['count'])
        for label in ['wet', 'heavy']:
            total[f'{label}_mae_mm'] = sums[f'{label}_absolute']/max(sums[f'{label}_count'], 1.)
            total[f'{label}_count'] = sums[f'{label}_count']
        return total

    report = {'checkpoint': str(args.checkpoint), 'data_dir': str(args.data_dir),
              'indices': indices, 'steps': args.steps, 'experiments': {}}
    report['initial'] = {s: evaluate(None, s, None, initial=True) for s in cache}
    report['bilinear'] = {s: evaluate(None, s, None, baseline=True) for s in cache}
    print(json.dumps({'initial': report['initial']}), flush=True)
    for name in ['reset_head', 'direct_adapter']:
        torch.manual_seed(42)
        feature_key = 'features' if name == 'reset_head' else 'direct'
        head = (VariableDecoder(config.embed_dim) if name == 'reset_head' else
                DirectPrecipitationAdapter(cache['train']['direct'].shape[1])).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=1e-4)
        best = float('inf')
        best_state = None
        best_step = 0
        curve = []
        rng = torch.Generator(device=device).manual_seed(42)
        for step in range(args.steps):
            index = torch.randint(args.samples, (16,), generator=rng, device=device)
            batch = {k: v[index] for k, v in cache['train'].items()}
            optimizer.zero_grad(set_to_none=True)
            prediction = batch['baseline']+head(batch[feature_key])
            loss, _ = objective(prediction, batch['target'], batch['lr'], batch['mask'])
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss {name}/{step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
            optimizer.step()
            if (step+1) % 100 == 0:
                validation = evaluate(head, 'selection', feature_key)
                row = {'step': step+1, 'train_batch_loss': float(loss.detach()), 'selection': validation}
                curve.append(row)
                if validation['total'] < best:
                    best, best_state, best_step = validation['total'], copy.deepcopy(head.state_dict()), step+1
                print(json.dumps({'experiment': name, **row}), flush=True)
        head.load_state_dict(best_state)
        result = {'best_step': best_step, 'curve': curve,
                  'metrics': {s: evaluate(head, s, feature_key) for s in cache}}
        report['experiments'][name] = result
        torch.save({'adapter': head.state_dict(), 'source_checkpoint': str(args.checkpoint),
                    'kind': name, 'model_config': config.to_dict(), 'best_step': best_step},
                   args.output_dir / f'{name}.pt')
        (args.output_dir/'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps({'experiment': name, 'result': result['metrics']}), flush=True)
    print('Adapter experiment complete', flush=True)


if __name__ == '__main__':
    main()
