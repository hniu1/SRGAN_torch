"""Extract exactly the 28 daily inputs/reference fields needed for four weeks."""
import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from refine_downscaling.daymet_prepare import read_dates


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    expected=[dt.date(2019,m,16)+dt.timedelta(days=i) for m in (1,4,7,11) for i in range(7)]
    args.output.mkdir(parents=True,exist_ok=False)
    for res in ('025deg','001deg'):
        for name in ('tmin','tmax','prcp'):
            source=args.source/res/name/f'daymet_TVA_{name}_2019_{res}.nc'
            target=args.output/res/name/source.name
            target.parent.mkdir(parents=True)
            with Dataset(source) as src:
                dates=[d.date() for d in read_dates(src)]
                indices=np.array([dates.index(d) for d in expected])
                with Dataset(target,'w') as dst:
                    dst.setncatts({a:src.getncattr(a) for a in src.ncattrs()})
                    dst.selected_dates=', '.join(d.isoformat() for d in expected)
                    dst.parent_source=str(source.resolve())
                    for dim,d in src.dimensions.items():dst.createDimension(dim,len(indices) if dim=='time' else len(d))
                    for key,v in src.variables.items():
                        attrs={a:v.getncattr(a) for a in v.ncattrs() if a!='_FillValue'}
                        options={'fill_value':v.getncattr('_FillValue')} if '_FillValue' in v.ncattrs() else {}
                        if v.ndim==3:
                            options.update(zlib=True,complevel=2,chunksizes=(1,min(200,len(dst.dimensions['lat'])),min(275,len(dst.dimensions['lon']))))
                        out=dst.createVariable(key,v.datatype,v.dimensions,**options)
                        out.setncatts(attrs)
                        assert 'time' not in v.dimensions or v.dimensions[0]=='time'
                        out[:]=v[indices] if 'time' in v.dimensions else v[:]
                with Dataset(target) as check:
                    assert [d.date() for d in read_dates(check)]==expected
                    assert check[name].shape[0]==28
            print('Selected 28 days:',target,flush=True)
    (args.output/'selected_dates.json').write_text(json.dumps({'dates':[d.isoformat() for d in expected],
        'source':str(args.source.resolve()),'days':28,'purpose':'Only Jan/Apr/Jul/Nov 16-22 inference and weekly comparison'},indent=2)+'\n')


if __name__=='__main__':main()
