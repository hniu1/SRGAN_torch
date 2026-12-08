#!/usr/bin/env python3
"""Queue the existing 40-year cascade after its self-resuming Stage 1 run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1 if Path(__file__).parent.name == 'scripts' else 3]
WORK = ROOT / 'artifacts/long_record_40y_v1'
SNAPSHOT = WORK / 'stage2_snapshot'
STATE = WORK / 'stage2_chain.json'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def submit_job(mode, *options):
    account = 'geo172' if mode == 'train' else 'cli138'
    command = ['sbatch', '--parsable', '--account=' + account,
               '--chdir=' + str(ROOT), '--cpus-per-task=6',
               '--output=' + str(WORK / (mode + '-%A_%a.out')),
               '--error=' + str(WORK / (mode + '-%A_%a.err')),
               '--job-name=long40_' + mode, *options,
               str(SNAPSHOT / 'continue.slurm'), mode]
    job = subprocess.check_output(command, text=True, cwd=ROOT).strip().split(';')[0]
    with (WORK / 'jobs.jsonl').open('a') as stream:
        stream.write(json.dumps({'job_id': job, 'action': mode,
                                 'workflow': str(SNAPSHOT)}) + '\n')
    print('Submitted', mode, job, flush=True)
    return job


def stage1_complete():
    return read(WORK / 'stage1/run/training_status.json')['complete'] is True


def queue(stage1_job):
    if STATE.exists():
        raise FileExistsError(f'A Stage 2 chain is already recorded: {STATE}')
    state = {'stage1_job': stage1_job}
    write(STATE, state)
    # Held until a gate sees actual completion, across all Stage-1 continuations.
    state['predictions'] = submit_job('predict', '--hold', '--partition=extended',
                                    '--nodes=1', '--ntasks=1', '--gpus-per-task=1',
                                    '--time=12:00:00', '--array=0-43%4')
    write(STATE, state)
    state['training'] = submit_job('train', '--partition=extended', '--nodes=2',
                                  '--ntasks-per-node=4', '--gpus-per-task=1',
                                  '--time=12:00:00',
                                  '--dependency=afterok:' + state['predictions'])
    write(STATE, state)
    state['gate'] = submit_gate(stage1_job)
    write(STATE, state)


def submit_gate(job):
    return submit_job('gate', '--partition=batch', '--nodes=1', '--ntasks=1',
                      '--time=00:05:00', '--dependency=afterany:' + job)


def gate():
    state = read(STATE)
    if stage1_complete():
        if not (WORK / 'stage1/run/best.pt').is_file():
            raise FileNotFoundError('Stage 1 is complete but its best checkpoint is absent')
        subprocess.run(['scontrol', 'release', state['predictions']], check=True)
        state['stage1_complete'] = True
        write(STATE, state)
        print('Stage 1 complete; released prediction array', state['predictions'], flush=True)
        return
    jobs = [json.loads(line) for line in (WORK / 'jobs.jsonl').read_text().splitlines()]
    continuations = [str(j['job_id']) for j in jobs
                     if j.get('action') == 'train' and j.get('model') == 'stage1']
    latest = continuations[-1]
    if latest == state['stage1_job']:
        raise RuntimeError('Stage 1 stopped without completion or a continuation; predictions remain held')
    state['stage1_job'] = latest
    state['gate'] = submit_gate(latest)
    write(STATE, state)


def checkpoint_hash():
    return hashlib.sha256((WORK / 'stage1/run/best.pt').read_bytes()).hexdigest()


def predict(year):
    if not stage1_complete():
        raise RuntimeError('Stage 1 has not finished')
    import numpy as np
    import torch
    from netCDF4 import Dataset
    from refine_downscaling.model import REFINE, REFINEConfig
    from refine_downscaling.stage2_data import Stage2FullFieldDataset
    from refine_downscaling.transforms import inverse_channels_numpy

    checkpoint_path = WORK / 'stage1/run/best.pt'
    digest = checkpoint_hash()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    manifest = read(WORK / 'stage1/data/manifest.json')
    if checkpoint['data_manifest'] != manifest:
        raise ValueError('Stage-1 checkpoint manifest differs from its prepared data')
    config = REFINEConfig.from_dict(checkpoint['model_config'])
    if tuple(config.variable_names) != tuple(manifest['variables']) or config.scale_factor != 4:
        raise ValueError('Unexpected Stage-1 checkpoint variables or scale')
    split = next(s for s, record in manifest['splits'].items() if year in record['years'])
    dataset = Stage2FullFieldDataset(WORK / 'stage1/data', split, config.variable_names)
    indices = np.flatnonzero(dataset.time[:, 0] == year)
    days = manifest['year_lengths'][str(year)]
    if len(indices) != days:
        raise ValueError(f'Incomplete time index for {year}')
    network = REFINE(config).cuda().eval()
    network.load_state_dict(checkpoint['model'])
    folder = WORK / 'predictions/stage1'
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f'Daymet_ERA5_{v}_dy_{year}_0p25deg.nc' for v in config.variable_names]
    if all(p.exists() for p in paths):
        for path in paths:
            with Dataset(path) as nc:
                if getattr(nc, 'stage1_checkpoint_sha256', None) != digest:
                    raise ValueError(f'Existing prediction has different provenance: {path}')
        print('Already generated', year, flush=True)
        dataset.close()
        return
    source = Path(manifest['source']['data_root'])
    with Dataset(source / f'Daymet_ERA5_prcp_dy_{year}_0p25deg.nc') as grid:
        lat, lon = np.asarray(grid['lat'][:]), np.asarray(grid['lon'][:])
        time_values = np.asarray(grid['time'][:])
        time_units = grid['time'].units
        calendar = getattr(grid['time'], 'calendar', 'standard')
    handles = []
    try:
        for name, path in zip(config.variable_names, paths):
            nc = Dataset(str(path) + '.tmp', 'w')
            handles.append(nc)
            for axis, values in [('lat', lat), ('lon', lon)]:
                nc.createDimension(axis, len(values))
                nc.createVariable(axis, 'f8', (axis,))[:] = values
            nc.createDimension('time', days)
            time_var = nc.createVariable('time', 'f8', ('time',))
            time_var[:] = time_values
            time_var.units, time_var.calendar = time_units, calendar
            field = nc.createVariable(f'{name}_dy', 'f4', ('time', 'lat', 'lon'),
                                      zlib=True, complevel=1, chunksizes=(1, len(lat), len(lon)))
            field.units = manifest['variable_metadata'][name]['units']
            nc.stage1_checkpoint = str(checkpoint_path)
            nc.stage1_checkpoint_sha256 = digest
            nc.stage1_training_years = json.dumps(manifest['splits']['train']['years'])
        for day, index in enumerate(indices):
            sample = dataset[int(index)]
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                result = network(*(sample[k][None].cuda() for k in
                                   ('lr', 'static_lr', 'static_hr', 'season')))
            physical = inverse_channels_numpy(result[0].float().cpu().numpy(),
                                               config.variable_names, dataset.specs)
            if not np.isfinite(physical).all():
                raise ValueError(f'Nonfinite prediction: {year}/{day + 1}')
            for channel, (name, nc) in enumerate(zip(config.variable_names, handles)):
                nc[f'{name}_dy'][day] = np.maximum(physical[channel], 0) if name == 'prcp' else physical[channel]
            if (day + 1) % 30 == 0:
                print(year, day + 1, '/', days, flush=True)
        for nc in handles:
            nc.close()
        handles.clear()
        for path in paths:
            Path(str(path) + '.tmp').replace(path)
        print('Generated complete year', year, flush=True)
    finally:
        for nc in handles:
            nc.close()
        dataset.close()


def train():
    if not stage1_complete():
        raise RuntimeError('Stage 1 has not finished')
    from netCDF4 import Dataset
    from refine_downscaling.stage2_data import load_stage2_manifest
    manifest = load_stage2_manifest(WORK / 'stage2/data')
    digest = checkpoint_hash()
    for year, record in manifest['stage1_predictions']['years'].items():
        for variable in manifest['variables']:
            path = record['path_template'].format(variable=variable, year=year)
            with Dataset(path) as nc:
                field = nc[f'{variable}_dy']
                if field.shape != (manifest['year_lengths'][year], *manifest['lr_shape']):
                    raise ValueError(f'Prediction shape differs: {path}')
                if getattr(nc, 'stage1_checkpoint_sha256', None) != digest:
                    raise ValueError(f'Prediction checkpoint differs: {path}')
    run = WORK / 'stage2/run'
    args = ['srun', sys.executable, '-u', str(SNAPSHOT / 'train.py'),
            '--data-dir', str(WORK / 'stage2/data'), '--run-dir', str(run),
            '--epochs', '100', '--batch-size', '4', '--patches-per-day', '8',
            '--validation-patches-per-day', '4', '--core-size', '8', '--halo', '2',
            '--embed-dim', '96', '--num-groups', '6', '--blocks-per-group', '6',
            '--num-heads', '6', '--window-size', '8', '--learning-rate', '2e-4',
            '--warmup-epochs', '5', '--amp', '--max-run-seconds', '36000']
    if (run / 'last.pt').exists():
        args += ['--resume', str(run / 'last.pt')]
    else:
        args += ['--init-backbone', str(WORK / 'stage1/run/best.pt')]
    subprocess.run(args, check=True)
    if read(run / 'training_status.json')['complete']:
        write(WORK / 'stage2_complete.json', {'complete': True})
        print('Stage 2 training complete', flush=True)
    else:
        job = submit_job('train', '--partition=extended', '--nodes=2',
                         '--ntasks-per-node=4', '--gpus-per-task=1', '--time=12:00:00',
                         '--dependency=afterok:' + os.environ['SLURM_JOB_ID'])
        state = read(STATE)
        state['training'] = job
        write(STATE, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['submit', 'gate', 'predict', 'train'])
    parser.add_argument('--stage1-job')
    args = parser.parse_args()
    sys.path.insert(0, str(SNAPSHOT))
    if args.mode == 'submit':
        if not args.stage1_job:
            parser.error('--stage1-job is required for submit')
        queue(args.stage1_job)
    elif args.mode == 'gate':
        gate()
    elif args.mode == 'predict':
        predict(1980 + int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        train()


if __name__ == '__main__':
    main()
