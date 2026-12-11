"""Crop cached weekly products to 32–38 N, 91–81 W; no inference or remapping."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from netCDF4 import Dataset

from scripts.plot_selected_week_inference import digest, replot_weekly, VARIABLES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--tva-boundary',type=Path,required=True)
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    meta=json.loads((args.source_dir/'plot_metadata.json').read_text())
    source=args.source_dir/meta['weekly_results']
    target=args.output_dir/source.name
    before=digest(source)
    with Dataset(source) as src:
        lat,lon=np.asarray(src['lat'][:]),np.asarray(src['lon'][:])
        iy=np.flatnonzero((lat>=32)&(lat<=38));ix=np.flatnonzero((lon>=-91)&(lon<=-81))
        assert len(iy)==600 and len(ix)==1000 and np.all(np.diff(iy)==1) and np.all(np.diff(ix)==1)
        ys,xs=slice(int(iy[0]),int(iy[-1])+1),slice(int(ix[0]),int(ix[-1])+1)
        with Dataset(target,'w') as dst:
            dst.setncatts({a:src.getncattr(a) for a in src.ncattrs()})
            dst.spatial_crop='Native-cell subset only: edges 32 to 38 N, -91 to -81 E; no interpolation'
            dst.parent_weekly_file=str(source.resolve());dst.parent_weekly_sha256=before
            for d,size in src.dimensions.items():dst.createDimension(d,len(iy) if d=='lat' else len(ix) if d=='lon' else len(size))
            for name,v in src.variables.items():
                options={'fill_value':v.getncattr('_FillValue')} if '_FillValue' in v.ncattrs() else {}
                if v.dimensions==('time','lat','lon'):options.update(zlib=True,complevel=4,chunksizes=(1,128,256))
                out=dst.createVariable(name,str if v.dtype==str else v.datatype,v.dimensions,**options)
                out.setncatts({a:v.getncattr(a) for a in v.ncattrs() if a!='_FillValue'})
                selection=tuple(ys if d=='lat' else xs if d=='lon' else slice(None) for d in v.dimensions)
                out[:]=v[selection]
        with Dataset(target) as dst:
            for name,v in src.variables.items():
                selection=tuple(ys if d=='lat' else xs if d=='lon' else slice(None) for d in v.dimensions)
                np.testing.assert_array_equal(np.ma.asarray(dst[name][:],dtype='f8').filled(np.nan) if v.dtype!=str else dst[name][:],
                                              np.ma.asarray(v[selection],dtype='f8').filled(np.nan) if v.dtype!=str else v[selection])
    # Recompute the full displayed-rectangle summary and temperature color scales.
    with (args.source_dir/'weekly_summary_2019.csv').open() as handle:
        reader=csv.DictReader(handle);columns=reader.fieldnames;rows=list(reader)
    with Dataset(target) as nc:
        weights=np.broadcast_to(np.cos(np.deg2rad(nc['lat'][:]))[:,None],(600,1000))
        for row in rows:
            variable=row['variable'];index=[w['start_date'] for w in meta['weeks']].index(row['start_date'])
            predicted=np.ma.asarray(nc[variable][index],dtype='f8').filled(np.nan)
            reference=np.ma.asarray(nc[variable+'_reference'][index],dtype='f8').filled(np.nan)
            valid=np.isfinite(predicted)&np.isfinite(reference)
            mean_p,mean_r=[float(np.average(a[valid],weights=weights[valid])) for a in (predicted,reference)]
            delta=predicted[valid]-reference[valid]
            row.update(region='cropped plotted rectangle 32–38 N, 91–81 W; cosine-latitude area means',matched_cells=int(valid.sum()),
                refine_area_mean=mean_p,reference_area_mean=mean_r,area_mean_bias=mean_p-mean_r,
                grid_cell_mae=float(abs(delta).mean()),grid_cell_rmse=float(np.sqrt((delta**2).mean())))
        for variable,_,_ in VARIABLES:
            fields=[np.ma.asarray(nc[key][:],dtype='f4').filled(np.nan) for key in (variable,variable+'_reference')]
            low=0. if variable=='prcp' else float(np.floor(min(np.nanmin(a) for a in fields)/5)*5)
            high=25. if variable=='prcp' else float(np.ceil(max(np.nanmax(a) for a in fields)/5)*5)
            if high<=low:high=low+5
            for week in meta['ranges'][variable].values():week['field_color_limits']=[low,high]
    with (args.output_dir/'weekly_summary_2019.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    meta['grid_shape']=[600,1000]
    meta['spatial_crop']={'bounds':{'south':32,'north':38,'west':-91,'east':-81},
        'no_interpolation':True,'source_weekly_file':str(source.resolve()),'source_weekly_sha256':before,
        'crop_script_sha256':digest(Path(__file__)),'daily_inference_files_unchanged':True,
        'verification':'All cropped data variables equal the corresponding native-cell slices exactly.'}
    (args.output_dir/'plot_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    replot_weekly(SimpleNamespace(output_dir=args.output_dir,tva_boundary=args.tva_boundary))
    assert digest(source)==before
    print('COMPLETE: cropped native 600 x 1000 grid, all 12 weekly figures; source data preserved.',flush=True)


if __name__=='__main__':main()
