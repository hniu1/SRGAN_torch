"""Compare original and reflected-context rainfall on real full-field inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from netCDF4 import Dataset

from refine_downscaling.inference import predict_full_field
from refine_downscaling.model import REFINE, REFINEConfig
from refine_downscaling.stage2_data import Stage2FullFieldDataset
from refine_downscaling.transforms import inverse_channels_numpy, transform_channels_numpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--cascade-input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = REFINEConfig.from_dict(checkpoint['model_config'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = REFINE(config).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    channel = config.variable_names.index('prcp')
    records = []
    for split, indices in [('val', [0, 181, 364]), ('test', [1, 102, 194, 287])]:
        dataset = Stage2FullFieldDataset(args.data_dir, split=split, variable_names=config.variable_names)
        try:
            for index in indices:
                sample = dataset[index]
                if split == 'test':
                    with Dataset(args.cascade_input) as source:
                        raw = np.stack([np.asarray(np.ma.filled(source[v][index], np.nan), dtype=np.float32)
                                        for v in config.variable_names])
                    valid = np.isfinite(raw).all(axis=0)
                    dynamic = transform_channels_numpy(np.nan_to_num(raw), config.variable_names, dataset.specs)
                    dynamic *= valid[None]
                    sample['lr'] = torch.from_numpy(dynamic)
                    sample['static_lr'][-1] *= torch.from_numpy(valid)
                inputs = [sample[key][None].to(device) for key in ('lr', 'static_lr', 'static_hr', 'season')]
                with torch.no_grad():
                    legacy = model(*inputs)
                    corrected = predict_full_field(model, *inputs)
                nonrain = [i for i, v in enumerate(config.variable_names) if v != 'prcp']
                assert torch.equal(legacy[:, nonrain], corrected[:, nonrain]), 'Temperature outputs changed'
                border = config.scale_factor // 2 + 3
                assert torch.equal(legacy[:, channel, border:-border, border:-border],
                                   corrected[:, channel, border:-border, border:-border]), 'Interior rainfall changed'
                valid_hr = dataset.static_hr[-1] > .5
                target = sample['target_raw'][channel].numpy()
                record = {'split': split, 'day_index': index, 'date_index': dataset.time[index].tolist(),
                          'inputs': 'stage1_predictions' if split == 'test' else 'reference_5km',
                          'temperature_outputs_identical': True, 'interior_rainfall_identical': True}
                for label, predicted in [('legacy', legacy), ('reflected_context', corrected)]:
                    physical = inverse_channels_numpy(predicted[0].float().cpu().numpy(), config.variable_names, dataset.specs)[channel]
                    valid = valid_hr & np.isfinite(target) & np.isfinite(physical)
                    error = physical[valid].astype(np.float64) - target[valid]
                    record[label] = {'max_mm_day': float(physical[valid].max()),
                                     'mae_mm_day': float(np.abs(error).mean()),
                                     'rmse_mm_day': float(np.sqrt(np.square(error).mean()))}
                records.append(record)
                print(json.dumps(record), flush=True)
        finally:
            dataset.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'checkpoint': str(args.checkpoint), 'comparisons': records}, indent=2) + '\n')


if __name__ == '__main__':
    main()
