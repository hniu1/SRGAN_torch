"""Create separate weekly presentation plots showing only the TVA service area."""
import argparse
import datetime as dt
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
import numpy as np
from netCDF4 import Dataset
from PIL import Image
from scripts.plot_selected_week_inference import VARIABLES, WEEKS, digest, week_name
from scripts.plot_annual_inference import boundaries, add_tva_outline
from utility_plot_spatial_statistics import _image_extent

def render(predicted, truth, variable, title, units, lat, lon, start, end, limits, output, boundary, bundle, clip_geometry, save_individual=True):
    extent = _image_extent(lon, lat)
    difference = predicted - truth
    limit = (10. if start == dt.date(2019, 7, 16) else 6.) if variable == 'prcp' else .5
    if variable == 'prcp':
        limits = (0., 25.)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), layout='constrained')
    fig.suptitle(f'{start:%B} 16–22, 2019 · Weekly mean {title.lower()}\nREFINE 25 → 5 → 1 km cascade vs. Daymet 1 km',
                 fontsize=18, fontweight='semibold')
    ranges = {'field_color_limits': list(limits), 'difference_color_limits': [-limit, limit]}
    for column, (label, values) in enumerate(zip(('REFINE', 'Reference', 'REFINE − Reference'), (predicted, truth, difference))):
        axis = axes[column]
        cmap = plt.get_cmap('RdBu_r' if column == 2 else ('YlGnBu' if variable == 'prcp' else 'RdYlBu_r')).copy()
        cmap.set_bad('#ffffff')
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit) if column == 2 else Normalize(*limits)
        image = axis.imshow(values, origin='lower', extent=extent, cmap=cmap, norm=norm,
                            interpolation='nearest', aspect=1 / np.cos(np.deg2rad(lat.mean())))
        clip = PathPatch(clip_geometry, transform=axis.transData)
        image.set_clip_path(clip)
        first_line = len(axis.lines)
        boundaries(axis)
        for line in axis.lines[first_line:]:
            line.set_clip_path(clip)
        axis.set_xlim(extent[:2]); axis.set_ylim(extent[2:]); add_tva_outline(axis, boundary)
        axis.set_title(f'Weekly mean | {label}', pad=10, fontweight='semibold')
        axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{abs(x):g}°W'))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{abs(y):g}°N'))
        axis.tick_params(labelsize=9)
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        axis.text(.015, .975, f'TVA range: {low:.3g} to {high:.3g} {units}', transform=axis.transAxes, fontsize=8, va='top',
                  bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none', 'pad': 3})
        ranges[label] = {'min': low, 'max': high}
        if column in (1, 2):
            colorbar = fig.colorbar(image, ax=list(axes[:2]) if column == 1 else axis,
                                    orientation='horizontal', shrink=.85, pad=.07, fraction=.055, label=units, extend='both')
            if column == 2:
                colorbar.set_ticks(np.linspace(-limit, limit, 5))
    stem = output / f'{variable}_{week_name(start)}'
    if save_individual:
        for extension in ('png', 'pdf'):
            fig.savefig(stem.with_suffix('.' + extension), dpi=220)
    bundle.savefig(fig); plt.close(fig)
    return ranges


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--tva-boundary',type=Path,required=True)
    args=p.parse_args()
    source_meta=args.source_dir/'plot_metadata.json'
    previous=json.loads(source_meta.read_text())
    source=args.source_dir/previous['weekly_results']
    before={str(f):digest(f) for f in (source,source_meta)}
    args.output_dir.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'savefig.facecolor':'white'})
    geometry=json.loads(args.tva_boundary.read_text())
    polygons=[]
    for feature in geometry['features']:
        g=feature['geometry']
        if g['type'] not in ('Polygon','MultiPolygon'):raise ValueError(g['type'])
        polygons.extend(g['coordinates'] if g['type']=='MultiPolygon' else [g['coordinates']])
    metadata={'source_weekly_file':str(source.resolve()),'source_sha256':before[str(source)],
        'boundary':str(args.tva_boundary.resolve()),'boundary_sha256':digest(args.tva_boundary),
        'mask_policy':'Grid centers inside TVA exterior rings, excluding holes. Exact polygon clipping also applied to raster and state lines.',
        'outside_tva':'white; no data displayed','native_values_unchanged':True,'no_interpolation':True,
        'weeks':previous['weeks'],'ranges':{},'plot_script_sha256':digest(Path(__file__))}
    with Dataset(source) as nc:
        lat,lon=np.asarray(nc['lat'][:]),np.asarray(nc['lon'][:])
        assert len(nc.dimensions['time'])==4 and (len(lat),len(lon))==(600,1000)
        xx,yy=np.meshgrid(lon,lat);points=np.column_stack([xx.ravel(),yy.ravel()])
        mask=np.zeros(len(points),dtype=bool);paths=[]
        for polygon in polygons:
            inside=MplPath(np.asarray(polygon[0])[:,:2]).contains_points(points)
            for hole in polygon[1:]:inside &= ~MplPath(np.asarray(hole)[:,:2]).contains_points(points)
            mask |= inside
            for index,ring in enumerate(polygon):
                xy=np.array(ring,dtype=float)[:,:2]
                if not np.array_equal(xy[0],xy[-1]):xy=np.vstack([xy,xy[0]])
                area=np.sum(xy[:-1,0]*xy[1:,1]-xy[1:,0]*xy[:-1,1])
                if (area>0)!=(index==0):xy=xy[::-1]
                codes=np.full(len(xy),MplPath.LINETO,dtype=np.uint8)
                codes[0]=MplPath.MOVETO;codes[-1]=MplPath.CLOSEPOLY
                paths.append(MplPath(xy,codes))
        clip_geometry=MplPath.make_compound_path(*paths)
        mask=mask.reshape(xx.shape)
        assert int(mask.sum())==197542
        metadata.update(grid_shape=list(mask.shape),tva_grid_cells=int(mask.sum()),bounds=previous['spatial_crop']['bounds'])
        for variable,title,units in VARIABLES:
            metadata['ranges'][variable]={}
            with PdfPages(args.output_dir/f'{variable}_selected_weeks_2019.pdf') as bundle:
                for i,(start,end) in enumerate(WEEKS):
                    assert previous['weeks'][i]['start_date']==start.isoformat()
                    a=np.ma.asarray(nc[variable][i],dtype='f4').filled(np.nan)
                    b=np.ma.asarray(nc[variable+'_reference'][i],dtype='f4').filled(np.nan)
                    predicted,truth=np.where(mask,a,np.nan),np.where(mask,b,np.nan)
                    assert np.isnan(predicted[~mask]).all() and np.isnan(truth[~mask]).all()
                    np.testing.assert_array_equal(predicted[mask],a[mask])
                    np.testing.assert_array_equal(truth[mask],b[mask])
                    limits=previous['ranges'][variable][week_name(start)]['field_color_limits']
                    metadata['ranges'][variable][week_name(start)]=render(predicted,truth,variable,title,units,
                        lat,lon,start,end,limits,args.output_dir,args.tva_boundary,bundle,clip_geometry)
                    print('Masked TVA plot:',variable,start,end,flush=True)
    pngs=sorted(args.output_dir.glob('*.png'));pdfs=sorted(args.output_dir.glob('*.pdf'))
    assert len(pngs)==12 and len(pdfs)==15
    for path in pngs:
        with Image.open(path) as im:im.verify()
    for path in pdfs:
        data=path.read_bytes();assert data.startswith(b'%PDF-')
        assert len(re.findall(rb'/Type\s*/Page\b',data))==(4 if 'selected_weeks' in path.name else 1)
    for path,sha in before.items():assert digest(Path(path))==sha
    metadata.update(complete=True,png_figures=len(pngs),pdf_exports=len(pdfs),source_files_unchanged=True)
    (args.output_dir/'plot_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('COMPLETE: 12 TVA-only weekly figures, 15 PDF exports; original values and source files preserved.',flush=True)


if __name__=='__main__':main()


