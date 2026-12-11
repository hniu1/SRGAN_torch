from pathlib import Path
import datetime as dt
import json,re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from netCDF4 import Dataset
from PIL import Image
from scripts.plot_weekly_inference import render,WEEKS,week_name,digest
root=Path('artifacts/inference/tva_train1982_2016_val2017_2018_test2019_2019/cascade_2019_428352')
folder=root/'weekly_statistics';metadata_path=folder/'plot_metadata.json';metadata=json.loads(metadata_path.read_text())
changed={'prcp_2019_07_16_22.png','prcp_2019_07_16_22.pdf','prcp_selected_weeks_2019.pdf'}
protected={p:digest(p) for p in folder.iterdir() if p.suffix in ['.png','.pdf','.nc','.csv'] and p.name not in changed}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'savefig.facecolor':'white'})
with Dataset(folder/metadata['weekly_results']) as nc, PdfPages(folder/'prcp_selected_weeks_2019.pdf') as bundle:
    lat,lon=np.asarray(nc['lat'][:]),np.asarray(nc['lon'][:])
    for i,(start,end) in enumerate(WEEKS):
        p=np.asarray(np.ma.filled(nc['prcp'][i],np.nan));t=np.asarray(np.ma.filled(nc['prcp_reference'][i],np.nan))
        selected=start==dt.date(2019,7,16)
        ranges=render(p,t,'prcp','Precipitation','mm/day',lat,lon,start,end,(0.,25.),folder,
                      Path('artifacts/tva_shape/tva_power_service_area.geojson'),bundle,save_individual=selected)
        if selected:metadata['ranges']['prcp'][week_name(start)]=ranges
assert metadata['ranges']['prcp']['2019_07_16_22']['difference_color_limits']==[-10.,10.]
for p,sha in protected.items():assert digest(p)==sha,p
with Image.open(folder/'prcp_2019_07_16_22.png') as im:im.verify()
for name in ['prcp_2019_07_16_22.pdf','prcp_selected_weeks_2019.pdf']:
    content=(folder/name).read_bytes();assert content.startswith(b'%PDF-')
    assert len(re.findall(rb'/Type\s*/Page\b',content))==(4 if 'selected_weeks' in name else 1)
metadata['presentation_update']['precipitation_difference_limits_by_week_mm_day']={k:v['difference_color_limits'] for k,v in metadata['ranges']['prcp'].items()}
metadata['presentation_update']['plot_script_sha256']=digest(Path('scripts/plot_weekly_inference.py'))
metadata_path.write_text(json.dumps(metadata,indent=2)+'\n')
print('July precipitation PNG/PDF and matching bundle updated to ±10 mm/day; other plots and data verified unchanged.',flush=True)
