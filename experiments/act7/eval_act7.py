import json,time,os
from pathlib import Path
import numpy as np,torch
import train_act7 as tr
ROOT=tr.ROOT
m=json.loads((ROOT/'dataset.json').read_text());split=json.loads((ROOT/'splits.json').read_text());stats=json.loads((ROOT/'normalization_train_only.json').read_text());lookup={e['source_episode']:e for e in m['episodes']};items=[lookup[p] for p in split['validation']]
base=Path(os.environ.get('ACT7_BASE','/out'));run=base/os.environ.get('ACT7_EVAL_RUN','run_20261128_042324_17099');dest=base/('offline_eval_'+str(time.time_ns()));dest.mkdir();torch.set_num_threads(4)
mean=torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1);std=torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1);ascale=torch.tensor(np.maximum(stats['action']['std'],.01),device='cuda');amean=torch.tensor(stats['action']['mean'],device='cuda');reports=[]
for step in tuple(int(value) for value in os.environ.get('ACT7_EVAL_STEPS','60000,100000').split(',')):
 policy=tr.ACTPolicy.from_pretrained(run/f'step_{step:06d}/policy').cuda().eval();acc={h:np.zeros(7) for h in (1,8,60)};counts={h:0 for h in acc};details=[]
 for item in items:
  ds=tr.Episodes([item],stats);loader=tr.DataLoader(ds,batch_size=16,shuffle=False,num_workers=0);preds=[];targets=[]
  with torch.no_grad():
   for b in loader:
    b={k:v.cuda() for k,v in b.items()}
    for role in tr.CAMERAS:b['observation.images.'+role]=(b['observation.images.'+role].float()/255-mean)/std
    p=policy.predict_action_chunk(b);assert torch.isfinite(p).all();err=(p-b['action']).abs()*ascale
    for h in acc:
     mask=(~b['action_is_pad'][:,:h]).unsqueeze(-1);acc[h]+=(err[:,:h]*mask).sum((0,1)).cpu().numpy();counts[h]+=int(mask.sum())
    preds.append((p[:,0]*ascale+amean).cpu().numpy());targets.append((b['action'][:,0]*ascale+amean).cpu().numpy())
  ds.close();p=np.concatenate(preds);t=np.concatenate(targets);name=Path(item['source_episode']).parents[1].name;np.savez_compressed(dest/f'{step}_{name}.npz',prediction=p,target=t);details.append({'episode':item['source_episode'],'first_action_mae':np.abs(p-t).mean(0).tolist()});print('EVALUATED',step,name,flush=True)
 report={'checkpoint_step':step,'horizons':{str(h):{'mae_joint_rad':(acc[h]/counts[h])[:6].tolist(),'gripper_mae':float((acc[h]/counts[h])[6]),'valid_targets':counts[h]} for h in acc},'episodes':details};reports.append(report);del policy;torch.cuda.empty_cache();(dest/'results.json').write_text(json.dumps(reports,indent=2))
print('OFFLINE_EVALUATION_COMPLETE',str(dest),flush=True)
