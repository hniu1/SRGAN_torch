"""Validate a deliberate grid extension without changing training manifests."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def load_expanded_static(bundle, data_dir, manifest, config):
    bundle, data_dir = Path(bundle), Path(data_dir)
    original = json.loads((bundle/'training_manifest_unchanged.json').read_text())
    extension = json.loads((bundle/'grid_extension.json').read_text())
    if original != manifest or Path(extension['original_manifest']).resolve() != (data_dir/'manifest.json').resolve():
        raise ValueError('Expanded bundle does not match the unchanged training manifest')
    if manifest.get('source',{}).get('layout') != 'daymet_tva':
        raise ValueError('Grid extension requires a TVA checkpoint/manifest')
    arrays, coordinates, offsets = {}, {}, {}
    mean, std = (float(manifest['static'][k]) for k in ('elevation_mean','elevation_std'))
    for tag in ('lr','hr'):
        lat, lon = [np.load(bundle/f'{axis}_{tag}.npy') for axis in ('lat','lon')]
        oldlat, oldlon = [np.load(data_dir/f'shared/{axis}_{tag}.npy') for axis in ('lat','lon')]
        resolution = float(manifest[f'{tag}_resolution_degrees'])
        if any(a.ndim != 1 or len(a)<2 or not np.isfinite(a).all() or not np.allclose(np.diff(a),resolution,atol=1e-7,rtol=0)
               for a in (lat,lon)):
            raise ValueError(f'{tag}: invalid grid spacing')
        # Only a southward extension is supported; this preserves attention phase.
        offset = int(round((oldlat[0]-lat[0])/resolution))
        if offset < 0 or len(lat)-offset != len(oldlat) or not np.allclose(lat[offset:],oldlat,atol=1e-7,rtol=0) or not np.array_equal(lon,oldlon):
            # Original coordinate files can differ in their harmless decimal representation.
            if offset < 0 or len(lat)-offset != len(oldlat) or not np.allclose(lat[offset:],oldlat,atol=1e-7,rtol=0) or lon.shape!=oldlon.shape or not np.allclose(lon,oldlon,atol=1e-7,rtol=0):
                raise ValueError(f'{tag}: grid does not preserve original cells')
        if offset % config.window_size:
            raise ValueError(f'{tag}: extension shifts attention-window positions')
        coords = np.load(bundle/f'coordinates_{tag}.npy').astype('f4')
        oldcoords = np.load(data_dir/f'shared/coordinates_{tag}.npy')
        h,w = len(lat),len(lon)
        if coords.shape != (2,h,w) or not np.isfinite(coords).all() or not np.array_equal(coords[:,offset:],oldcoords):
            raise ValueError(f'{tag}: original position coordinates changed')
        for c in range(2):
            expected = (oldcoords[c,0,0]+(np.arange(h)[:,None]-offset)*(oldcoords[c,1,0]-oldcoords[c,0,0])
                        + np.arange(w)[None,:]*(oldcoords[c,0,1]-oldcoords[c,0,0]))
            np.testing.assert_allclose(coords[c,:offset],expected[:offset],atol=2e-6,rtol=1e-6)
        elev = np.load(bundle/f'elevation_{tag}.npy').astype('f4')
        valid = np.load(bundle/f'valid_{tag}.npy').astype(bool)
        if elev.shape!=(h,w) or valid.shape!=(h,w) or not np.isfinite(elev[valid]).all():
            raise ValueError(f'{tag}: invalid terrain/mask')
        # As in training preparation, missing terrain has zero normalized height.
        norm = (np.nan_to_num(elev,nan=mean)-mean)/std
        arrays[tag] = np.concatenate([norm[None],coords,valid[None].astype('f4')]).astype('f4')
        if not np.isfinite(arrays[tag]).all():
            raise ValueError('Nonfinite static model input')
        coordinates[tag] = (lat,lon)
        offsets[tag] = offset
    scale = config.scale_factor
    lrshape, hrshape = arrays['lr'].shape[1:],arrays['hr'].shape[1:]
    if tuple(n*scale for n in lrshape)!=hrshape or offsets['lr']*scale!=offsets['hr']:
        raise ValueError('Expanded stage grids have incompatible scale factors')
    for lo,hi in zip(coordinates['lr'],coordinates['hr']):
        np.testing.assert_allclose(lo,hi.reshape(-1,scale).mean(axis=1),atol=1e-7,rtol=0)
    return SimpleNamespace(static_lr=arrays['lr'],static_hr=arrays['hr']), coordinates, extension
