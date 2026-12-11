"""Matched daily interpolation benchmarks for the selected 28 TVA days."""
import argparse
import csv
import datetime as dt
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.path import Path as PolygonPath
from netCDF4 import Dataset

from refine_downscaling.daymet_prepare import read_dates, read_grid, check_grid

VARIABLES=('tmin','tmax','prcp')
DATES=[dt.date(2019,m,16)+dt.timedelta(days=i) for m in (1,4,7,11) for i in range(7)]


def load(a):
    return np.ma.asarray(a,dtype='f4').filled(np.nan)


def prepare_inputs(args):
    dest=args.output/'real005_inputs'
    dest.mkdir(parents=True,exist_ok=False)
    for name in VARIABLES:
        srcpath=args.expanded/'005deg'/name/f'daymet_TVA_{name}_2019_005deg.nc'
        target=dest/f'{name}.nc'
        with Dataset(srcpath) as src,Dataset(target,'w') as dst:
            dates=[d.date() for d in read_dates(src)]
            indices=np.array([dates.index(d) for d in DATES])
            for dim,d in src.dimensions.items():dst.createDimension(dim,28 if dim=='time' else len(d))
            dst.setncatts({k:src.getncattr(k) for k in src.ncattrs()})
            dst.parent_source=str(srcpath.resolve())
            for key,v in src.variables.items():
                options={'fill_value':v.getncattr('_FillValue')} if '_FillValue' in v.ncattrs() else {}
                if v.ndim==3:options.update(zlib=True,complevel=2)
                out=dst.createVariable(key,v.datatype,v.dimensions,**options)
                out.setncatts({k:v.getncattr(k) for k in v.ncattrs() if k!='_FillValue'})
                assert 'time' not in v.dimensions or v.dimensions[0]=='time'
                out[:]=v[indices] if 'time' in v.dimensions else v[:]
        with Dataset(target) as nc:assert [d.date() for d in read_dates(nc)]==DATES
        print('Prepared real 0.05-degree input:',target,flush=True)


def polygon_mask(lat,lon,geo):
    x,y=np.meshgrid(lon,lat);points=np.column_stack([x.ravel(),y.ravel()]);mask=np.zeros(len(points),bool)
    for feature in geo['features']:
        g=feature['geometry']
        for polygon in (g['coordinates'] if g['type']=='MultiPolygon' else [g['coordinates']]):
            inside=PolygonPath(np.asarray(polygon[0])[:,:2]).contains_points(points)
            for hole in polygon[1:]:inside &= ~PolygonPath(np.asarray(hole)[:,:2]).contains_points(points)
            mask |= inside
    mask=mask.reshape(x.shape)
    return {'tva':mask,'tva_original_latitudes':mask&(y>=32.5),'tva_added_south':mask&(y<32.5)}


def interpolate(a,factor,log=False,two_step=False):
    if log:a=np.log1p(np.maximum(a,0))
    x=torch.from_numpy(np.ascontiguousarray(a))[None,None]
    if two_step:
        x=F.interpolate(x,scale_factor=5,mode='bilinear',align_corners=False)
        x=F.interpolate(x,scale_factor=5,mode='bilinear',align_corners=False)
    else:x=F.interpolate(x,scale_factor=factor,mode='bilinear',align_corners=False)
    a=x[0,0].numpy()
    return np.maximum(np.expm1(a),0) if log else a


def scores(args):
    torch.set_num_threads(4)
    geo=json.loads(args.boundary.read_text())
    cases=[('stage1',args.run/'predicted_005deg.nc','025deg','005deg',5),
           ('stage2_real005',args.output/'stage2_real005.nc','005deg','001deg',5),
           ('full_cascade',args.run/'predicted_001deg.nc','025deg','001deg',25)]
    totals={};sources={};scope_cells={};checks={}
    for case,pred_path,lrres,hrres,factor in cases:
        with ExitStack() as stack:
            predicted=stack.enter_context(Dataset(pred_path))
            assert [d.date() for d in read_dates(predicted)]==DATES
            lat,lon=read_grid(predicted);scopes=polygon_mask(lat,lon,geo)
            scope_cells[case]={k:int(v.sum()) for k,v in scopes.items()}
            checks[case]={'temperature_order_enforced':True,'raw_temperature_order_available':False,'negative_rainfall_pixels':0,'temperature_order_violations_after_enforcement':0}
            sources[case]={'predictions':str(pred_path.resolve()),'input_resolution':lrres,'target_resolution':hrres,'references':{}}
            for name in VARIABLES:
                if lrres=='005deg':input_path=args.output/'real005_inputs'/f'{name}.nc'
                else:input_path=args.run/'selected_inputs'/lrres/name/f'daymet_TVA_{name}_2019_{lrres}.nc'
                if hrres=='005deg':ref_path=args.expanded/hrres/name/f'daymet_TVA_{name}_2019_{hrres}.nc'
                else:ref_path=args.run/'selected_inputs'/hrres/name/f'daymet_TVA_{name}_2019_{hrres}.nc'
                inputs=stack.enter_context(Dataset(input_path));ref=stack.enter_context(Dataset(ref_path))
                check_grid(read_grid(ref),(lat,lon),str(ref_path))
                inlat,inlon=read_grid(inputs)
                np.testing.assert_allclose(inlat,lat.reshape(-1,factor).mean(axis=1),rtol=0,atol=1e-7)
                np.testing.assert_allclose(inlon,lon.reshape(-1,factor).mean(axis=1),rtol=0,atol=1e-7)
                assert [d.date() for d in read_dates(inputs)]==DATES
                ref_dates=[d.date() for d in read_dates(ref)];lookup={d:i for i,d in enumerate(ref_dates)}
                sources[case]['references'][name]=str(ref_path.resolve())
                for day,date in enumerate(DATES):
                    coarse=load(inputs[name][day]);truth=load(ref[name][lookup[date]]);model=load(predicted[name][day])
                    variants={'refine':model,'bilinear_physical':interpolate(coarse,factor)}
                    if factor==25:variants['bilinear_two_step_physical']=interpolate(coarse,factor,two_step=True)
                    if name=='prcp':
                        variants['bilinear_log1p']=interpolate(coarse,factor,log=True)
                        if factor==25:variants['bilinear_two_step_log1p']=interpolate(coarse,factor,log=True,two_step=True)
                        checks[case]['negative_rainfall_pixels']+=int((model[np.isfinite(model)]<0).sum())
                    common=np.isfinite(truth)&np.logical_and.reduce([np.isfinite(v) for v in variants.values()])
                    assert common[scopes['tva']].all(),(case,name,date,'Missing TVA samples')
                    for scope,mask in scopes.items():
                        valid=mask&common
                        assert valid.any(),(case,scope)
                        t=truth[valid].astype('f8')
                        for method,values in variants.items():
                            error=values[valid].astype('f8')-t
                            # Sum physical-unit errors in float64 over daily grid-cell pairs.
                            increment=np.array([len(error),abs(error).sum(),(error**2).sum(),error.sum()],dtype='f8')
                            for period in ('all_28_days',f'{date.month:02d}_16_22'):
                                key=(case,name,scope,period,method)
                                if key not in totals:totals[key]=np.zeros(4,dtype='f8')
                                totals[key]+=increment
                    if day==0 or day==27:print('Scored',case,name,date,flush=True)
            for day in range(28):
                a,b=load(predicted['tmin'][day]),load(predicted['tmax'][day])
                checks[case]['temperature_order_violations_after_enforcement']+=int((a>b+1e-5).sum())
            assert checks[case]['negative_rainfall_pixels']==0
            assert checks[case]['temperature_order_violations_after_enforcement']==0
    rows=[]
    for (case,name,scope,period,method),(n,ae,se,bias) in sorted(totals.items()):
        model=totals[case,name,scope,period,'refine']
        mae=ae/n;model_mae=model[1]/model[0]
        rows.append({'case':case,'variable':name,'units':'mm/day' if name=='prcp' else 'degC','scope':scope,
            'period':period,'method':method,'valid_pixel_days':int(n),'mae':mae,'rmse':float(np.sqrt(se/n)),
            'bias':bias/n,'refine_mae_improvement_percent':None if method=='refine' else 100*(mae-model_mae)/mae,
            'refine_rmse_improvement_percent':None if method=='refine' else 100*(np.sqrt(se/n)-np.sqrt(model[2]/model[0]))/np.sqrt(se/n)})
    for row in rows:
        case,name,scope,period=row['case'],row['variable'],row['scope'],row['period']
        assert row['valid_pixel_days']==int(totals[case,name,scope,period,'refine'][0])
    report={'days':28,'dates':[d.isoformat() for d in DATES], 'sources':sources,'scope_grid_cells':scope_cells,'physical_checks':checks,
        'aggregation':'Daily, unweighted valid grid-cell–day errors in physical units; not weekly means. Identical finite masks for all methods within each case/variable/day.',
        'interpolation':'torch bilinear, align_corners=False, native aligned grid before TVA masking. No fine-grid weather supplied to a baseline.',
        'primary_baseline':'bilinear_physical: ordinary physical-unit interpolation; direct 25x for full cascade.',
        'secondary_baselines':'For precipitation, interpolate log1p then inverse (zero-residual model-space baseline). Full cascade also includes two successive 5x interpolation steps.',
        'improvement_formula':'100 * (baseline MAE - REFINE MAE) / baseline MAE; negative means REFINE is worse.',
        'limits':'Selected 28 days of retrospective 2019 Daymet reconstruction; spatially correlated samples; no independent-observation or other-year generalization claim.',
        'rows':rows}
    (args.output/'baseline_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    with (args.output/'baseline_metrics.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    primary=[r for r in rows if r['scope']=='tva' and r['period']=='all_28_days' and r['method'] in ('refine','bilinear_physical')]
    print(json.dumps(primary,indent=2),flush=True)
    print('COMPLETE',args.output,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--expanded',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--boundary',type=Path,required=True)
    p.add_argument('--prepare-inputs',action='store_true')
    args=p.parse_args()
    if args.prepare_inputs:prepare_inputs(args)
    else:scores(args)


if __name__=='__main__':main()
