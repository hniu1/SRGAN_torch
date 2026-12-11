"""Check reflected backbone context on validation rainfall, without training."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from refine_downscaling.model import REFINE, REFINEConfig
from refine_downscaling.inference import predict_full_field
from refine_downscaling.stage2_data import Stage2FullFieldDataset
from refine_downscaling.transforms import inverse_channels_numpy


def main():
    root = Path('artifacts/runs/tva_train1982_2016_val2017_2018_test2019_2019')
    checkpoint = torch.load(root / 'stage1_lux_391896/best.pt', map_location='cpu', weights_only=False)
    config = REFINEConfig.from_dict(checkpoint['model_config'])
    model = REFINE(config).cuda().eval()
    model.load_state_dict(checkpoint['model'])
    dataset = Stage2FullFieldDataset(Path('daymet/prepared') / root.name / 'stage1', split='val')
    records = []
    try:
        for index in (0, 91, 181, 274, 364, 455, 545, 638, 729):
            sample = dataset[index]
            dynamic, low, high, season = [sample[k][None].cuda() for k in ('lr', 'static_lr', 'static_hr', 'season')]
            halo, margin = config.window_size, config.window_size * config.scale_factor
            with torch.no_grad():
                legacy = model(dynamic, low, high, season)
                contextual = model(F.pad(dynamic, (halo,) * 4, mode='reflect'),
                                   F.pad(low, (halo,) * 4, mode='reflect'),
                                   F.pad(high, (margin,) * 4, mode='reflect'), season)
                contextual = contextual[..., margin:-margin, margin:-margin]
                corrected = predict_full_field(model, dynamic, low, high, season)
                assert torch.equal(legacy[:, :2], corrected[:, :2])
                assert torch.equal(legacy[:, 2, 10:-10, 10:-10], corrected[:, 2, 10:-10, 10:-10])
            target = sample['target_raw'][2].numpy()
            valid = sample['valid_hr'][0].numpy() > .5
            edge = valid.copy(); edge[10:-10, 10:-10] = False
            record = {'day_index': index, 'date_index': dataset.time[index].tolist()}
            for name, values in [('legacy', legacy), ('reflected', contextual), ('corrected_residual_edge', corrected)]:
                rainfall = inverse_channels_numpy(values[0].cpu().numpy(), config.variable_names, dataset.specs)[2]
                error = rainfall - target
                record[name] = {'edge_mae': float(np.abs(error[edge]).mean()),
                                'edge_rmse': float(np.sqrt(np.square(error[edge]).mean())),
                                'edge_bias': float(error[edge].mean()), 'max': float(rainfall[valid].max())}
            records.append(record)
            print(json.dumps(record), flush=True)
    finally:
        dataset.close()
    out = Path('artifacts/diagnostics/precipitation_boundary_reflection/stage1_report.json')
    out.write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
