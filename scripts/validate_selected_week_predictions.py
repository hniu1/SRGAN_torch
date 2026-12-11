"""Require finite predictions over the full TVA service area, including new south."""
import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as PolygonPath
from netCDF4 import Dataset

from refine_downscaling.daymet_prepare import read_dates, read_grid


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--reference-root',type=Path,required=True)
    p.add_argument('--boundary',type=Path,required=True)
    p.add_argument('--expected-days',type=int,default=28)
    args=p.parse_args()
    report={'predictions':str(args.predictions),'checks':{}}
    with Dataset(args.predictions) as nc:
        lat,lon=read_grid(nc);dates=read_dates(nc)
        assert len(dates)==args.expected_days
        if args.expected_days==365:
            assert [d.date() for d in dates]==[dt.date(2019,1,1)+dt.timedelta(days=i) for i in range(365)]
        assert [d.date() for d in dates]==[dt.date(2019,m,16)+dt.timedelta(days=i) for m in (1,4,7,11) for i in range(7)]
        assert (len(lat),len(lon))==(800,1100)
        assert np.allclose(np.diff(lat),.01) and np.allclose(np.diff(lon),.01)
        xx,yy=np.meshgrid(lon,lat);points=np.column_stack([xx.ravel(),yy.ravel()])
        service=np.zeros(len(points),dtype=bool)
        for feature in json.loads(args.boundary.read_text())['features']:
            g=feature['geometry']
            for polygon in (g['coordinates'] if g['type']=='MultiPolygon' else [g['coordinates']]):
                ring=np.asarray(polygon[0]);assert (ring[:,1]>lat[0]).all() and (ring[:,1]<lat[-1]).all()
                assert (ring[:,0]>lon[0]).all() and (ring[:,0]<lon[-1]).all()
                inside=PolygonPath(ring).contains_points(points)
                for hole in polygon[1:]: inside &= ~PolygonPath(np.asarray(hole)).contains_points(points)
                service |= inside
        service=service.reshape(xx.shape);south=service & (yy<32.5)
        assert south.any()
        report.update(days=len(dates),shape=[len(lat),len(lon)],tva_cells=int(service.sum()),new_southern_tva_cells=int(south.sum()))
        fields={}
        for name in ('tmin','tmax','prcp'):
            path=args.reference_root/'001deg'/name/f'daymet_TVA_{name}_2019_001deg.nc'
            with Dataset(path) as ref:
                assert np.allclose(ref['lat'][:],lat) and np.allclose(ref['lon'][:],lon)
            minimum,maximum=np.inf,-np.inf
            missing=0
            # Chunked checks retain bounded memory and cover every day/cell.
            for day in range(len(dates)):
                a=np.ma.asarray(nc[name][day],dtype='f4').filled(np.nan)
                missing+=int((~np.isfinite(a[service])).sum())
                minimum=min(minimum,float(np.nanmin(a)));maximum=max(maximum,float(np.nanmax(a)))
                if name=='prcp': assert np.nanmin(a)>=0
            assert missing==0,(name,missing)
            report['checks'][name]={'missing_tva_cell_days':missing,'full_grid_range':[minimum,maximum]}
        violations=0
        for day in range(len(dates)):
            violations+=int(np.ma.sum(nc['tmin'][day]>nc['tmax'][day]+1e-5))
        assert violations==0
        report['temperature_order_violations']=violations
    report['status']='passed'
    target=args.predictions.with_suffix('.validation.json')
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
