"""Check one GPU training/validation batch per prepared TVA stage.

Run from the repository root with python -m scripts.check_lux_training
inside a Lux GPU allocation. This does not create production checkpoints.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

from pipeline_02_train import load_training_layout, run_epoch
from refine_downscaling.losses import MultivariableLoss
from refine_downscaling.model import REFINE, REFINEConfig
from refine_downscaling.transforms import specs_from_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path,
        default=Path("daymet/prepared/tva_train1982_2016_val2017_2018_test2019_2019"),
    )
    args = parser.parse_args()
    assert torch.cuda.is_available(), "A GPU allocation is required"
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    print(f"PyTorch={torch.__version__}, HIP={torch.version.hip}", flush=True)
    print(f"GPU={torch.cuda.get_device_name(device)}", flush=True)
    print(f"Compiled targets={torch._C._cuda_getArchFlags()}", flush=True)
    assert "gfx950" in torch._C._cuda_getArchFlags(), "gfx950 support required"
    assert torch.cuda.is_bf16_supported(), "bfloat16 support required"
    for stage in (1, 2):
        data_dir = args.data_root / f"stage{stage}"
        manifest, dataset_class = load_training_layout(data_dir)
        config = REFINEConfig(
            variable_names=tuple(manifest["variables"]),
            scale_factor=int(manifest["scale_factor"]),
            num_groups=6,
            blocks_per_group=6,
        )
        model = REFINE(config).to(device)
        objective = MultivariableLoss(
            variable_names=config.variable_names,
            specs=specs_from_manifest(manifest),
            scale_factor=config.scale_factor,
        ).to(device)
        optimizer = AdamW(model.parameters(), lr=2e-4)
        for split in ("train", "val"):
            dataset = dataset_class(data_dir, split=split, random_patches=False)
            try:
                loader = DataLoader(Subset(dataset, range(4)), batch_size=4)
                metrics = run_epoch(
                    model, loader, objective, device, amp=True,
                    optimizer=optimizer if split == "train" else None,
                )
                assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
                print(f"Stage {stage} {split}: {json.dumps(metrics)}", flush=True)
            finally:
                dataset.close()
        del optimizer, objective, model
        torch.cuda.empty_cache()
    print("Both TVA stages passed GPU forward/backward and validation checks.", flush=True)


if __name__ == "__main__":
    main()
