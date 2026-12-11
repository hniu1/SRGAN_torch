"""Independent 0.25-to-0.01 benchmark using physical-coordinate SciPy interpolation."""
import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from matplotlib.path import Path as PolygonPath
from netCDF4 import Dataset, num2date


def dates(nc):
    t=nc['time']
    return [dt.date(d.year,d.month,d.day) for d in num2date(t[:],t.units,getattr(t,'calendar','standard'))]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--boundary',type=Path,required=True)
    args=p.parse_args()
    previous=json.loads((args.evaluation/'baseline_metrics.json').read_text())
    expected=[dt.date(2019,m,16)+dt.timedelta(days=i) for m in (1,4,7,11) for i in range(7)]
    saved={(r['variable'],r['method']):r for r in previous['rows'] if r['case']=='full_cascade' and r['scope']=='tva' and r['period']=='all_28_days'}
    report={'method':'Independent scipy RegularGridInterpolator, linear in actual latitude/longitude coordinates, float64. Direct 0.25-degree inputs only; no intermediate 0.05-degree weather.',
            'dates':[d.isoformat() for d in expected],'rows':[]}
    with Dataset(args.run/'predicted_001deg.nc') as model:
        assert dates(model)==expected
        lat,lon=np.asarray(model['lat'][:]),np.asarray(model['lon'][:])
        xx,yy=np.meshgrid(lon,lat);points=np.column_stack([xx.ravel(),yy.ravel()]);mask=np.zeros(len(points),bool)
        for feature in json.loads(args.boundary.read_text())['features']:
            g=feature['geometry']
            for poly in (g['coordinates'] if g['type']=='MultiPolygon' else [g['coordinates']]):
                inside=PolygonPath(np.asarray(poly[0])[:,:2]).contains_points(points)
                for hole in poly[1:]:inside &= ~PolygonPath(np.asarray(hole)[:,:2]).contains_points(points)
                mask |= inside
        mask=mask.reshape(xx.shape);query=np.column_stack([yy[mask],xx[mask]])
        assert int(mask.sum())==197542
        for name in ['tmin','tmax','prcp']:
            cp=args.run/'selected_inputs/025deg'/name/f'daymet_TVA_{name}_2019_025deg.nc'
            rp=args.run/'selected_inputs/001deg'/name/f'daymet_TVA_{name}_2019_001deg.nc'
            totals={method:np.zeros(4,dtype='f8') for method in ('bilinear','refine')}
            with Dataset(cp) as coarse,Dataset(rp) as reference:
                assert dates(coarse)==dates(reference)==expected
                clat,clon=[np.asarray(coarse[axis][:],dtype='f8') for axis in ('lat','lon')]
                assert query[:,0].min()>clat.min() and query[:,0].max()<clat.max()
                assert query[:,1].min()>clon.min() and query[:,1].max()<clon.max()
                for day in range(28):
                    source=np.ma.asarray(coarse[name][day],dtype='f8').filled(np.nan)
                    truth=np.ma.asarray(reference[name][day],dtype='f8').filled(np.nan)[mask]
                    inferred=np.ma.asarray(model[name][day],dtype='f8').filled(np.nan)[mask]
                    # Uses the 32 x 44 source directly; interpolation at 197,542
                    # fine-grid TVA centers, with no resampling intermediate.
                    baseline=RegularGridInterpolator((clat,clon),source,method='linear',bounds_error=True)(query)
                    assert np.isfinite(truth).all() and np.isfinite(inferred).all() and np.isfinite(baseline).all()
                    for method,field in [('bilinear',baseline),('refine',inferred)]:
                        error=field-truth
                        totals[method]+=np.array([len(error),abs(error).sum(),(error**2).sum(),error.sum()])
            result={'variable':name,'valid_pixel_days':int(totals['bilinear'][0])}
            for method,values in totals.items():
                n,ae,se,bias=values
                result[method]={'mae':float(ae/n),'rmse':float(np.sqrt(se/n)),'bias':float(bias/n)}
                old=saved[name,'bilinear_physical' if method=='bilinear' else 'refine']
                for metric,value in result[method].items():
                    assert abs(value-old[metric])<1e-5,(name,method,metric,value,old[metric])
            result['mae_reduction_percent']=100*(1-result['refine']['mae']/result['bilinear']['mae'])
            result['rmse_reduction_percent']=100*(1-result['refine']['rmse']/result['bilinear']['rmse'])
            assert abs(result['mae_reduction_percent']-saved[name,'bilinear_physical']['refine_mae_improvement_percent'])<.001
            assert abs(result['rmse_reduction_percent']-saved[name,'bilinear_physical']['refine_rmse_improvement_percent'])<.001
            report['rows'].append(result)
            print(json.dumps(result),flush=True)
    report['passed']=True
    target=args.evaluation/'independent_direct_bilinear_verification.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: Independent coordinate-based interpolation reproduces reported reductions.',flush=True)


if __name__=='__main__':main()
