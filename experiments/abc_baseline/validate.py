import csv,json,sys,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
import numpy as np
from PIL import Image
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'tested baseline'))
sys.path.insert(0,str(root))
from model import NormalizedRegressor,NormalizationStats,get_inference_transform
from eval_project_a import _haversine_m
torch.set_num_threads(6)
config=json.loads((out/'run_config.json').read_text())
weight=out/'best_model.pth'
assert hashlib.sha256(weight.read_bytes()).hexdigest()==(out/'weights.sha256').read_text().split()[0]
model=NormalizedRegressor(pretrained=False)
model.set_normalization(NormalizationStats(**config['train_only_normalization']))
model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True)
model.eval()
rows=[]
transform=get_inference_transform()
def load(r):
 with Image.open(root/r['original_path']) as im:return transform(im.convert('RGB'))
for area in 'ABC':
 with (out/f'{area}_split_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
  selected=[r for r in csv.DictReader(f) if r['split']=='validation']
 with ThreadPoolExecutor(max_workers=4) as pool:images=list(pool.map(load,selected))
 with torch.inference_mode():
  pred=torch.cat([model(torch.stack(images[i:i+32])) for i in range(0,len(images),32)]).tolist()
 for r,p in zip(selected,pred):
  actual=[float(r[k]) for k in ('latitude','longitude')]
  rows.append([area,r['filename'],r['original_path'],*actual,*p,_haversine_m(actual,p)])
assert len(rows)==108
def write(n,h,r):
 with (out/n).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(h);w.writerows(r)
write('validation_predictions_reproduced.csv',['area','filename','original_path','latitude','longitude','pred_latitude','pred_longitude','error_m'],rows)
summary=[]
for a in ['overall','A','B','C']:
 r=[x for x in rows if a=='overall' or x[0]==a]
 mean=float(np.mean([x[-1] for x in r]))
 summary.append([a,len(r),mean]);print(a,len(r),f'{mean:.6f}',flush=True)
write('validation_summary_reproduced.csv',['area','photos','mean_haversine_m'],summary)
assert round(summary[0][2],2)==45.74
