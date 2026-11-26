import os,sys,csv,json,math
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
out=Path(__file__).resolve().parent
root=out.parents[1]
quick=out.parent/'ABC_baseline_quick'
sys.path.insert(0,str(root/'tested baseline'))
import train as base
from preprocess import compute_norm_stats, get_inference_transform
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,h,r):
 with (out/p).open('w',encoding='utf-8',newline='') as f:
  w=csv.writer(f); w.writerow(h); w.writerows(r)
args=base.parse_args()
torch.set_num_threads(min(6,os.cpu_count() or 1))
device=base.resolve_device()
data={}; allrows={}
for area,p in [('A',out.parent/'A_split_manifest.csv'),('B',quick/'B_split_manifest.csv'),('C',quick/'C_split_manifest.csv')]:
 rows=read(p); assert len(rows)==len({r['original_path'] for r in rows})
 paths={str(x.relative_to(root)) for x in (root/'raw_photos'/area).rglob('*') if x.is_file() and not x.name.startswith('.')}
 assert paths=={r['original_path'] for r in rows}
 groups={}
 for r in rows:
  assert groups.setdefault(r['split_group'],r['split'])==r['split']
  r['area']=area
  if area=='A':r['split_group']='A:'+r['split_group']
 for s in ('train','validation'):
  rr=[r for r in rows if r['split']==s]
  n=f'{area}_{s}_input.csv'
  write(n,['image_path','Latitude','Longitude'],((os.path.relpath(root/r['original_path'],out),r['latitude'],r['longitude']) for r in rr))
  transform=get_inference_transform()
  images=torch.empty((len(rr),3,224,224))
  def load(item):
   i,r=item
   with Image.open(root/r['original_path']) as im:
    images[i].copy_(transform(im.convert('RGB')))
  with ThreadPoolExecutor(max_workers=4) as pool:
   for _ in pool.map(load,enumerate(rr)): pass
  labels=torch.tensor([(float(r['latitude']),float(r['longitude'])) for r in rr],dtype=torch.float32)
  data[area,s]=(images,labels)
  del images,labels
  allrows[area,s]=rr
  print('prepared',area,s,len(rr),flush=True)
assert len(allrows['A','train'])==95 and len(allrows['A','validation'])==24
torch.manual_seed(42)
model=base.NormalizedRegressor(pretrained=True).to(device)
initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
del model
import statistics
from hashlib import sha256
assert args.epochs==10
x=torch.cat([data[a,'train'][0] for a in 'ABC'])
y=torch.cat([data[a,'train'][1] for a in 'ABC'])
assert len(x)==len(y)==583
assert [len(allrows[a,'validation']) for a in 'ABC']==[24,59,25]
stats=compute_norm_stats(y)
old=json.loads((quick/'ABC_config.json').read_text())
assert asdict(stats)==old['normalization'] and str(device)==old['device']
assert all(getattr(args,k)==old[k] for k in ('batch_size','lr','step_size','gamma','shuffle'))
model=base.NormalizedRegressor(pretrained=False)
model.load_state_dict(initial,strict=True)
model.set_normalization(stats)
model=model.to(device)
torch.manual_seed(42)
optimizer=Adam(model.parameters(),lr=args.lr)
scheduler=StepLR(optimizer,step_size=args.step_size,gamma=args.gamma)
criterion=nn.MSELoss()
areas=('overall','A','B','C')
pred_header=['area','split_group','filename','original_path','latitude','longitude','pred_latitude','pred_longitude','error_m']
@torch.inference_mode()
def evaluate():
 model.eval()
 rows=[]
 for a in 'ABC':
  pred=np.concatenate([model(xx.to(device)).cpu().numpy() for xx,_ in base.batch_iterator(*data[a,'validation'],args.batch_size,shuffle=False)])
  for p,r in zip(pred,allrows[a,'validation']):
   target=tuple(float(r[k]) for k in ('latitude','longitude'))
   p=tuple(float(q) for q in p)
   d=base.haversine_distance_meters(target,p)
   assert math.isfinite(d)
   rows.append([a,r['split_group'],r['filename'],r['original_path'],*target,*p,d])
 assert len(rows)==108
 return rows
def metrics(rows):
 return [float(np.mean([r[-1] for r in rows if a=='overall' or r[0]==a])) for a in areas]
def save_atomic(name,obj):
 p=out/name
 tmp=p.with_suffix('.tmp')
 torch.save(obj,tmp)
 tmp.replace(p)
history=[]
best=math.inf
for ep in range(1,11):
 lr=optimizer.param_groups[0]['lr']
 loss=base.train_one_epoch(model,x,y,args.batch_size,args.shuffle,optimizer,criterion,device)
 assert math.isfinite(loss)
 scheduler.step()
 rows=evaluate()
 ms=metrics(rows)
 history.append([ep,lr,loss,*ms])
 write('epoch_metrics.csv',['epoch','learning_rate','train_normalized_mse_loss',*(a+'_mean_m' for a in areas)],history)
 if ep==2:
  write('epoch2_validation_predictions.csv',pred_header,rows)
 if ms[0]<best:
  best,best_ep,best_ms=ms[0],ep,ms
  save_atomic('best_model.pth',model.state_dict())
  write('best_validation_predictions.csv',pred_header,rows)
 save_atomic('last_training_state.pth',dict(epoch=ep,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),torch_rng_state=torch.get_rng_state(),normalization=asdict(stats)))
 print(f'Epoch {ep:02}/10 loss {loss:.5f} overall {ms[0]:.6f} A {ms[1]:.6f} B {ms[2]:.6f} C {ms[3]:.6f} best epoch {best_ep}',flush=True)
model.load_state_dict(torch.load(out/'best_model.pth',map_location=device,weights_only=True),strict=True)
rows=evaluate()
assert metrics(rows)==best_ms
write('best_validation_predictions.csv',pred_header,rows)
center=tuple(statistics.mean(float(r[k]) for a in 'ABC' for r in allrows[a,'train']) for k in ('latitude','longitude'))
fixed=metrics([r[:-1]+[base.haversine_distance_meters(tuple(r[4:6]),center)] for r in rows])
fixed_old={r['area']:float(r['fixed_mean_m']) for r in read(quick/'fixed_center_comparison.csv')}
assert all(math.isclose(v,fixed_old[a],abs_tol=1e-8) for a,v in zip(areas,fixed))
historical={r['area']:float(r['abc_mean_m']) for r in read(quick/'validation_summary.csv')}
m2=history[1][3:]
write('validation_comparison.csv',['area','photos','fixed_center_mean_m','epoch2_mean_m','best_epoch_mean_m','improvement_vs_epoch2_m','historical_epoch2_mean_m','new_minus_historical_epoch2_m'],(
 [a,n,f,e,b,e-b,historical[a],e-historical[a]] for a,n,f,e,b in zip(areas,[108,24,59,25],fixed,m2,best_ms)))
old_pred={r['original_path']:r for r in read(quick/'validation_predictions.csv')}
new_pred=read(out/'epoch2_validation_predictions.csv')
assert {r['original_path'] for r in new_pred}==set(old_pred)
epoch2_exact=all(float(r[k])==float(old_pred[r['original_path']][oldk]) for r in new_pred for k,oldk in [('pred_latitude','abc_latitude'),('pred_longitude','abc_longitude')])
(out/'run_config.json').write_text(json.dumps(dict(**{**old, "epochs": 10},requested_epochs=10,best_epoch=best_ep,best_overall_mean_m=best,
 train_only_normalization=asdict(stats),fixed_train_mean_lat_lon=center,
 historical_epoch2_mean_m=historical,epoch2_exactly_reproduced_predictions=epoch2_exact,
 validation_photos={'overall':108,'A':24,'B':59,'C':25},test_photos_read=0,
 started_from='ImageNet weights + seeded regression head; historical checkpoint was model-only',
 manifest_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in (out.parent/'A_split_manifest.csv',quick/'B_split_manifest.csv',quick/'C_split_manifest.csv')},
 torch_version=str(torch.__version__)),indent=2)+'\n')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,4.7),layout='constrained')
for i,a in enumerate(areas):
 ax.plot([r[0] for r in history],[r[3+i] for r in history],marker='o',label=a.capitalize(),linewidth=2.5 if i==0 else 1.3)
ax.axvline(2,linestyle=':',color='gray',label='Epoch 2 reference')
ax.axvline(best_ep,linestyle='--',color='#444',label=f'Best overall: epoch {best_ep}')
ax.set(xlabel='Epoch',ylabel='Mean Haversine error (m)',title='A+B+C validation error by epoch',xticks=range(1,11))
ax.grid(axis='y',alpha=.25); ax.legend(ncols=2)
for ext in ('png','svg'):fig.savefig(out/f'validation_curve.{ext}',dpi=170)
print('complete',best_ep,best_ms,'epoch2 reproduced',epoch2_exact,flush=True)
