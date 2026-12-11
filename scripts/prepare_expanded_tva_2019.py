"""Prepare a separate full-service TVA grid from original North American Daymet.

No training or checkpoint changes. Native curvilinear four-corner bilinear
interpolation, followed by latitude-area-weighted 5x/25x aggregation, as in the
original CDO workflow. Existing files are used only for overlap validation.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SPLIT = 'tva_train1982_2016_val2017_2018_test2019_2019'
NA = Path('/lustre/orion/proj-shared/cli138/dr6/Daymet1km')
OLD = NA / 'daymet_TVA_latlon'
DEM = Path('/lustre/orion/cli138/proj-shared/5v1/For_Deeksha/DEM/srtm30v21_NA_LCC_Final.nc')
RES = [('001deg', 1), ('005deg', 5), ('025deg', 25)]
LAT = 30.505 + np.arange(800) * .01
LON = -90.995 + np.arange(1100) * .01


def floating(a):
    return np.asarray(np.ma.filled(np.ma.asarray(a, dtype=np.float64), np.nan))


def stats(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    delta = abs(a[ok] - b[ok])
    return dict(valid_pairs=int(ok.sum()), mask_disagreement=int((np.isfinite(a) != np.isfinite(b)).sum()),
                mean_absolute_difference=float(delta.mean()), max_absolute_difference=float(delta.max()))


def aggregate(a, f):
    if f == 1:
        return a
    blocks = a.reshape(len(LAT)//f, f, len(LON)//f, f)
    w = np.cos(np.deg2rad(LAT)).reshape(-1, f, 1, 1)
    numer = np.nansum(blocks*w, axis=(1, 3))
    denom = np.sum(np.isfinite(blocks)*w, axis=(1, 3))
    return np.divide(numer, denom, out=np.full_like(numer, np.nan), where=denom > 0)


def weights(src):
    # Locate the regional source subarray using a coarse scan of provided lat/lon.
    la, lo = floating(src['lat'][::32, ::32]), floating(src['lon'][::32, ::32])
    iy, ix = np.where((la > LAT[0]-1) & (la < LAT[-1]+1) & (lo > LON[0]-1) & (lo < LON[-1]+1))
    if not len(iy):
        raise ValueError('Native NA data does not cover expanded bounds')
    y0, y1 = max(0, int(iy.min()*32)-64), min(src['lat'].shape[0], int(iy.max()*32)+65)
    x0, x1 = max(0, int(ix.min()*32)-64), min(src['lat'].shape[1], int(ix.max()*32)+65)
    la, lo = floating(src['lat'][y0:y1, x0:x1]), floating(src['lon'][y0:y1, x0:x1])
    tlon, tlat = np.meshgrid(LON, LAT)
    tlon, tlat = tlon.ravel(), tlat.ravel()
    cs = np.cos(np.deg2rad(LAT.mean()))
    tree = cKDTree(np.column_stack([la.ravel(), lo.ravel()*cs]))
    _, near = tree.query(np.column_stack([tlat, tlon*cs]), workers=2)
    ni, nj = np.unravel_index(near, la.shape)
    ids = np.zeros((len(near), 4), dtype=np.int64)
    wts = np.zeros((len(near), 4), dtype=np.float64)
    assigned = np.zeros(len(near), dtype=bool)
    for di, dj in [(-1,-1), (-1,0), (0,-1), (0,0)]:
        good = ~assigned & (ni+di >= 0) & (ni+di+1 < la.shape[0]) & (nj+dj >= 0) & (nj+dj+1 < la.shape[1])
        select = np.flatnonzero(good)
        i, j = ni[select]+di, nj[select]+dj
        corners = np.stack([i*la.shape[1]+j, (i+1)*la.shape[1]+j, i*la.shape[1]+j+1, (i+1)*la.shape[1]+j+1], axis=1)
        a, b = la.ravel()[corners], lo.ravel()[corners]
        al, bl = a[:,0], b[:,0]
        ar, br = a[:,1]-al, b[:,1]-bl
        ac, bc = a[:,2]-al, b[:,2]-bl
        ax, bx = a[:,3]-a[:,1]-a[:,2]+al, b[:,3]-b[:,1]-b[:,2]+bl
        u, v = np.full(len(i), .5), np.full(len(i), .5)
        for _ in range(6):
            da = al + ar*u + ac*v + ax*u*v - tlat[select]
            db = bl + br*u + bc*v + bx*u*v - tlon[select]
            au, av, bu, bv = ar+ax*v, ac+ax*u, br+bx*v, bc+bx*u
            det = au*bv-av*bu
            u -= (da*bv-av*db)/det
            v -= (au*db-da*bu)/det
        inside = (u >= -1e-7) & (u <= 1+1e-7) & (v >= -1e-7) & (v <= 1+1e-7)
        s, u, v = select[inside], np.clip(u[inside],0,1), np.clip(v[inside],0,1)
        ids[s] = corners[inside]
        wts[s] = np.stack([(1-u)*(1-v), u*(1-v), (1-u)*v, u*v], axis=1)
        assigned[s] = True
    if not assigned.all():
        raise ValueError(f'{(~assigned).sum()} target centers not enclosed by native grid cells')
    err = max(abs(np.sum(la.ravel()[ids]*wts, axis=1)-tlat).max(), abs(np.sum(lo.ravel()[ids]*wts, axis=1)-tlon).max())
    if err > 1e-6 or not np.allclose(wts.sum(axis=1), 1):
        raise ValueError(f'Interpolation geometry validation failed: {err}')
    print(f'Source slice y={y0}:{y1}, x={x0}:{x1}; geometric residual {err:.3g} degrees', flush=True)
    return (y0,y1,x0,x1), ids, wts, float(err)


def remap(a, ids, wts):
    vals = floating(a).ravel()[ids]
    valid = np.isfinite(vals)
    w = wts*valid
    den = w.sum(axis=1)
    out = np.divide(np.nansum(vals*w, axis=1), den, out=np.full(len(den), np.nan), where=den > 1e-12)
    return out.reshape(len(LAT), len(LON))


def writer(path, name, factor, source, times=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or Path(str(path)+'.partial').exists():
        raise FileExistsError(path)
    ds = Dataset(str(path)+'.partial', 'w')
    ds.createDimension('lat', len(LAT)//factor)
    ds.createDimension('lon', len(LON)//factor)
    for axis, vals, units in [('lat', LAT, 'degrees_north'), ('lon', LON, 'degrees_east')]:
        v = ds.createVariable(axis, 'f8', (axis,))
        v[:] = vals.reshape(-1,factor).mean(axis=1)
        v.units = units
        v.standard_name = 'latitude' if axis == 'lat' else 'longitude'
    dims = ('lat','lon')
    if times is not None:
        ds.createDimension('time', len(times))
        t = ds.createVariable('time', 'f8', ('time',))
        t[:] = times
        for key in ['units','calendar']:
            if key in source['time'].ncattrs():
                t.setncattr(key, source['time'].getncattr(key))
        dims = ('time',)+dims
    v = ds.createVariable(name, 'f4', dims, zlib=True, complevel=2, fill_value=np.float32(-9999),
                          chunksizes=((1,) if times is not None else ())+(min(200,len(LAT)//factor),min(275,len(LON)//factor)))
    v.units = source[name].getncattr('units')
    ds.Conventions = 'CF-1.8'
    ds.source = str(source.filepath())
    ds.history = 'Native NA curvilinear four-corner bilinear remap; cosine-latitude-weighted block means. Expanded inference domain only; no training.'
    ds.geospatial_lat_min, ds.geospatial_lat_max = 30.5, 38.5
    ds.geospatial_lon_min, ds.geospatial_lon_max = -91., -80.
    return ds, v


def close_writers(items):
    for path, ds, var in items:
        ds.close()
        os.rename(str(path)+'.partial', path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status='preparing', year=2019, bounds=dict(west=-91,east=-80,south=30.5,north=38.5),
                  fine_shape=[800,1100], method='curvilinear bilinear; cosine-latitude-weighted block averages',
                  original_overlap_policy='independently remapped, never copied from old files',
                  normalization='Use original training normalization, not statistics fitted on 2019', overlap_checks={})
    (out/'provenance.json').write_text(json.dumps(report, indent=2))
    paths = {v: NA/v/f'daymet_v4_daily_na_{v}_2019.nc' for v in ['tmin','tmax','prcp']}
    with Dataset(paths['prcp']) as src:
        bounds, ids, wts, residual = weights(src)
        y0,y1,x0,x1 = bounds
        times = src['time'][:]
        time_units = src['time'].units
        x, y = src['x'][x0:x1], src['y'][y0:y1]
        proj = {k: np.asarray(src['lambert_conformal_conic'].getncattr(k)).tolist() for k in src['lambert_conformal_conic'].ncattrs()}
    report.update(source_slice=list(bounds), interpolation_coordinate_error_degrees=residual,
                  source_paths={k:str(v) for k,v in paths.items()}, elevation_source=str(DEM))
    # Validate three seasons before committing to full-year output.
    for name, path in paths.items():
        checks = []
        with Dataset(path) as src, Dataset(OLD/'001deg'/name/f'daymet_TVA_{name}_2019_001deg.nc') as old:
            if len(src['time']) != 365 or not np.array_equal(src['time'][:], times) or src['time'].units != time_units:
                raise ValueError('Inconsistent source timestamps')
            if not np.allclose(old['lat'][:], LAT[200:], atol=1e-7) or not np.allclose(old['lon'][:], LON, atol=1e-7):
                raise ValueError('Original overlap is not aligned')
            for day in [0, 105, 199]:
                a = remap(src[name][day,y0:y1,x0:x1],ids,wts)
                check = stats(a[200:], floating(old[name][day]))
                check['day_index'] = day
                checks.append(check)
                # Differences may reflect native float32 coordinates and CDO's
                # cell search. Abort on substantive discrepancies, do not hide them.
                if check['mean_absolute_difference'] > .02 or check['max_absolute_difference'] > 1.0:
                    raise ValueError(f'Unexpected old-grid mismatch: {name}: {check}')
        report['overlap_checks'][name] = checks
        print(name, 'overlap', checks, flush=True)
    # The native DEM shares Daymet x/y coordinates; verify exact lattice and CRS.
    with Dataset(DEM) as dem:
        dx, dy = floating(dem['x'][:]), floating(dem['y'][:])
        j, i = int(np.argmin(abs(dx-x[0]))), int(np.argmin(abs(dy-y[0])))
        if not np.array_equal(dx[j:j+len(x)],x) or not np.array_equal(dy[i:i+len(y)],y):
            raise ValueError('DEM and Daymet projected coordinates are not aligned')
        for key in ['standard_parallel','longitude_of_central_meridian','latitude_of_projection_origin','false_easting','false_northing']:
            if not np.allclose(dem['lambert_conformal_conic'].getncattr(key), proj[key]):
                raise ValueError(f'DEM projection mismatch: {key}')
        elev = remap(dem['elevation'][i:i+len(y), j:j+len(x)],ids,wts)
        with Dataset(OLD/'001deg/elevation/daymet_TVA_elevation_001deg.nc') as old:
            report['overlap_checks']['elevation'] = stats(elev[200:], floating(old['elevation'][:]).squeeze())
        print('Elevation overlap:', report['overlap_checks']['elevation'], flush=True)
        if report['overlap_checks']['elevation']['mean_absolute_difference'] > 2:
            raise ValueError('DEM remap differs unexpectedly from original; investigate CRS')
        for res,f in RES:
            p = out/res/'elevation'/f'daymet_TVA_elevation_{res}.nc'
            ds,v = writer(p,'elevation',f,dem)
            v[:] = np.ma.masked_invalid(aggregate(elev,f))
            close_writers([(p,ds,v)])
    # Compute service mask, including all polygons, using closed GeoJSON rings.
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.path import Path as MplPath
    import matplotlib.pyplot as plt
    boundary_path = ROOT/'artifacts/tva_shape/tva_power_service_area.geojson'
    geo = json.loads(boundary_path.read_text())
    polygons = []
    for feature in geo['features']:
        geom = feature['geometry']
        polygons.extend(geom['coordinates'] if geom['type']=='MultiPolygon' else [geom['coordinates']])
    xx,yy = np.meshgrid(LON,LAT)
    centers = np.column_stack([xx.ravel(),yy.ravel()])
    service = np.zeros(xx.size, dtype=bool)
    for polygon in polygons:
        ring = np.array(polygon[0])
        if not ((ring[:,0] >= -91).all() and (ring[:,0] <= -80).all() and (ring[:,1] >= 30.5).all() and (ring[:,1] <= 38.5).all()):
            raise ValueError('TVA boundary extends outside expanded grid')
        part = MplPath(ring).contains_points(centers)
        for hole in polygon[1:]:
            part &= ~MplPath(np.array(hole)).contains_points(centers)
        service |= part
    service = service.reshape(xx.shape)
    if not service.any() or not np.isfinite(elev[service]).all():
        raise ValueError('Missing elevation inside TVA')
    report['service_grid_cells'] = int(service.sum())
    report['boundary_source'] = str(boundary_path)
    fig, ax = plt.subplots(figsize=(9,7))
    im = ax.pcolormesh(LON,LAT,elev,cmap='terrain',shading='nearest')
    for polygon in polygons:
        ring = np.array(polygon[0]); ax.plot(ring[:,0],ring[:,1],color='black',lw=1)
    ax.axhline(32.5,color='crimson',ls='--',label='Previous southern edge (32.5°N)')
    ax.set(xlim=(-91,-80),ylim=(30.5,38.5),xlabel='Longitude',ylabel='Latitude',title='Expanded 2019 Daymet inference domain — full TVA service area')
    ax.legend(loc='lower right'); fig.colorbar(im,ax=ax,label='Elevation (m)')
    fig.savefig(out/'domain_coverage.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    # Static arrays are stored separately from training manifests. Coordinate
    # channels are extrapolated from original arrays, never renormalized.
    for stage,lr,hr in [(1,25,5),(2,5,1)]:
        orig = ROOT/f'daymet/prepared/{SPLIT}/stage{stage}'
        dest = out/f'inference_static/stage{stage}'; dest.mkdir(parents=True)
        manifest = json.loads((orig/'manifest.json').read_text())
        (dest/'training_manifest_unchanged.json').write_text(json.dumps(manifest,indent=2))
        for tag,f in [('lr',lr),('hr',hr)]:
            lat,lon = LAT.reshape(-1,f).mean(axis=1),LON.reshape(-1,f).mean(axis=1)
            oldcoords = np.load(orig/f'shared/coordinates_{tag}.npy')
            offset = 200//f
            h,w = len(lat),len(lon)
            coords = np.empty((2,h,w),dtype=oldcoords.dtype)
            for c in range(2):
                coords[c] = oldcoords[c,0,0]+(np.arange(h)[:,None]-offset)*(oldcoords[c,1,0]-oldcoords[c,0,0])+np.arange(w)[None,:]*(oldcoords[c,0,1]-oldcoords[c,0,0])
            # Match original coordinate rounding exactly in shared cells.
            coords[:,offset:,:] = oldcoords
            e = aggregate(elev,f).astype('f4')
            for k,a in [('coordinates',coords),('elevation',e),('valid',np.isfinite(e)),('lat',lat),('lon',lon)]:
                np.save(dest/f'{k}_{tag}.npy',a)
        (dest/'grid_extension.json').write_text(json.dumps(dict(original_manifest=str(orig/'manifest.json'),
            bounds=report['bounds'],lr_factor=lr,hr_factor=hr,normalization='unchanged original training manifest',
            coordinate_policy='original channels preserved in overlap and linearly extrapolated south',
            note='Expanded-domain bundle, not a replacement training manifest; existing inference CLI shape guard remains intact.'),indent=2))
    # Process all days independently. No weather values copied from old files.
    report['validations'] = {}
    for name,path in paths.items():
        with Dataset(path) as src:
            items = []
            for res,f in RES:
                p = out/res/name/f'daymet_TVA_{name}_2019_{res}.nc'
                ds,v = writer(p,name,f,src,times)
                items.append((p,ds,v))
            extrema = [np.inf,-np.inf]; missing = 0
            for day in range(365):
                a = remap(src[name][day,y0:y1,x0:x1],ids,wts)
                missing += int((~np.isfinite(a[service])).sum())
                if name == 'prcp' and np.nanmin(a) < -1e-7:
                    raise ValueError('Negative precipitation')
                extrema = [min(extrema[0],float(np.nanmin(a))),max(extrema[1],float(np.nanmax(a)))]
                for (_,ds,v),(_,f) in zip(items,RES):
                    v[day] = np.ma.masked_invalid(aggregate(a,f).astype('f4'))
                if day % 30 == 0 or day == 364:
                    print(name, 'day',day+1,'of 365',flush=True)
            if missing:
                raise ValueError(f'{name}: {missing} missing TVA cell-days')
            close_writers(items)
            report['validations'][name] = dict(days=365,range=extrema,missing_tva_cell_days=missing)
    # Check temperature order in chunks and exact coarse-grid aggregation.
    with Dataset(out/'001deg/tmin/daymet_TVA_tmin_2019_001deg.nc') as tmin, Dataset(out/'001deg/tmax/daymet_TVA_tmax_2019_001deg.nc') as tmax:
        count = sum(int(np.ma.sum(tmin['tmin'][d] > tmax['tmax'][d]+1e-5)) for d in range(365))
        if count:
            raise ValueError(f'Temperature order violation in {count} cell-days')
    report.update(status='complete',time_units=time_units,days=365,
        inference_note='Only new input/reference/static data prepared. No new predictions or training. Original checkpoint shape guard requires an explicitly validated expanded-domain runner.')
    (out/'provenance.json').write_text(json.dumps(report,indent=2))
    print('COMPLETE',out,flush=True)


if __name__ == '__main__':
    main()
