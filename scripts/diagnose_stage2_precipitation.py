"""Controlled FP32 precipitation overfit and decoder-recovery experiments.

Uses deterministic training/validation patches, never the test split. Writes
only to a new output directory; production checkpoints are read-only.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

from refine_downscaling.data import validate_checkpoint_manifest
from refine_downscaling.losses import MultivariableLoss, masked_mean
from refine_downscaling.model import REFINE, REFINEConfig, VariableDecoder
from refine_downscaling.stage2_data import Stage2NetCDFPatchDataset
from refine_downscaling.transforms import specs_from_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=160)
    parser.add_argument('--samples', type=int, default=16)
    parser.add_argument('--validation-samples', type=int, default=32)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    assert torch.cuda.is_available(), 'Run inside a GPU allocation'
    device = torch.device('cuda')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = REFINEConfig.from_dict(checkpoint['model_config'])
    assert config.scale_factor == 5 and 'prcp' in config.variable_names
    channel = config.variable_names.index('prcp')
    model = REFINE(config).to(device)
    model.load_state_dict(checkpoint['model'])
    initial = copy.deepcopy(model.state_dict())
    datasets = {}
    indices = {}
    batches = {}
    for split, count in [('train', args.samples), ('val', args.validation_samples)]:
        dataset = Stage2NetCDFPatchDataset(args.data_dir, split, random_patches=False,
                                           patches_per_day=4)
        datasets[split] = dataset
        validate_checkpoint_manifest(checkpoint, dataset.manifest)
        # Cover seasons, years and spatial origins without changing patches.
        days = np.linspace(0, len(dataset.time) - 1, count, dtype=int)
        indices[split] = [int(day * 4 + i % 4) for i, day in enumerate(days)]
        batches[split] = []
        for start in range(0, count, 4):
            batch = default_collate([dataset[i] for i in indices[split][start:start+4]])
            batches[split].append({k: v.to(device) for k, v in batch.items()})
        dataset.close()
    manifest = datasets['train'].manifest
    specs = specs_from_manifest(manifest)
    objective = MultivariableLoss(config.variable_names, specs, scale_factor=5).to(device)

    def forward(batch):
        return model(batch['lr'], batch['static_lr'], batch['static_hr'], batch['season'])

    def metrics(split, baseline=False):
        model.eval()
        totals = {}
        with torch.no_grad():
            for batch in batches[split]:
                bilinear = F.interpolate(batch['lr'], scale_factor=5, mode='bilinear', align_corners=False)
                prediction = bilinear if baseline else forward(batch)
                _, components = objective(prediction, batch['target'], batch['lr'], batch['loss_mask'])
                components['correction_mse'] = masked_mean(
                    (prediction[:, channel:channel+1] - bilinear[:, channel:channel+1]).square(), batch['loss_mask'])
                for key, value in components.items():
                    totals[key] = totals.get(key, 0.) + float(value)
        return {k: v / len(batches[split]) for k, v in totals.items()}

    report = {'checkpoint': str(args.checkpoint), 'checkpoint_epoch': checkpoint['epoch'],
              'data_dir': str(args.data_dir), 'indices': indices, 'steps': args.steps,
              'device': torch.cuda.get_device_name(), 'experiments': {}}
    report['bilinear'] = {s: metrics(s, True) for s in batches}
    report['initial'] = {s: metrics(s) for s in batches}
    print(json.dumps({'bilinear': report['bilinear'], 'initial': report['initial']}), flush=True)

    # Conservation ablation has identical initialization, optimizer and batches.
    experiments = [
        ('full_conservation', False, False, .05, 5e-5),
        ('full_no_conservation', False, False, 0., 5e-5),
        ('reset_head', True, False, .05, 5e-4),
        ('reset_normalized_head', True, True, .05, 5e-4),
    ]
    for name, reset, normalize, conservation, lr in experiments:
        started = time.monotonic()
        torch.manual_seed(42)
        model.load_state_dict(initial)
        model.requires_grad_(not reset)
        head = model.decoders[channel]
        if reset:
            head.load_state_dict(VariableDecoder(config.embed_dim).state_dict())
            head.requires_grad_(True)
        hook = None
        if normalize:
            # No learned parameters; per-sample RMS makes the test independent
            # of the collapsed decoder's small activation scale.
            hook = head.register_forward_pre_hook(
                lambda module, inputs: (inputs[0] / inputs[0].square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6),))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        curve = []
        for step in range(args.steps):
            # eval mode deliberately disables stochastic regularization in this
            # tiny overfit test while preserving autograd.
            model.eval()
            batch = batches['train'][step % len(batches['train'])]
            optimizer.zero_grad(set_to_none=True)
            prediction = forward(batch)
            _, components = objective(prediction, batch['target'], batch['lr'], batch['loss_mask'])
            loss = components['prcp_data'] + conservation * components['precipitation_conservation']
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss: {name}/{step}')
            loss.backward()
            head_grad = float(torch.linalg.vector_norm(torch.stack([
                p.grad.norm() for p in head.parameters() if p.grad is not None])))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step == 0 or (step+1) % 40 == 0:
                record = {'step': step+1, 'loss': float(loss.detach()), 'head_gradient_norm': head_grad}
                curve.append(record)
                print(json.dumps({'experiment': name, **record}), flush=True)
        result = {'train': metrics('train'), 'val': metrics('val'), 'curve': curve,
                  'seconds': time.monotonic()-started, 'learning_rate': lr,
                  'conservation_weight': conservation, 'frozen_backbone': reset,
                  'normalized_head_input': normalize}
        report['experiments'][name] = result
        torch.save({'model': model.state_dict(), 'model_config': config.to_dict(),
                    'normalized_precipitation_input': normalize,
                    'source_checkpoint': str(args.checkpoint)}, args.output_dir / f'{name}.pt')
        if hook:
            hook.remove()
        (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps({'experiment': name, 'result': result}), flush=True)
    print('Diagnostic complete', flush=True)


if __name__ == '__main__':
    main()
