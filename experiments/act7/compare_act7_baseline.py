import json
from pathlib import Path
import numpy as np
import h5py
base=Path('/home/user01/data/jaka_trial_20261201')
evaldir=base/'act7_train/offline_eval_1795950372155674833'
manifest=json.loads((base/'prepared_1795805865669873334/dataset.json').read_text())
lookup={Path(e['source_episode']).parents[1].name:e for e in manifest['episodes']}
rows=[]; totals={}
for step in (60000,100000):
 sums=np.zeros((2,7)); count=0
 for file in sorted(evaldir.glob(f'{step}_*.npz')):
  name=file.stem.split('_',1)[1]; item=lookup[name]
  z=np.load(file); p=z['prediction']; t=z['target']
  with h5py.File(item['hdf5'],'r') as f:
   s=f['observations/qpos'][:]; a=f['action'][:]
  assert s.shape==t.shape==p.shape
  assert np.allclose(a,t,atol=1e-5)
  err=np.abs(p-t); hold=np.abs(s-t)
  sums+=np.stack([err.sum(0),hold.sum(0)]); count+=len(t)
  rows.append(dict(step=step,session=name,review=item.get('visual_review'),model_mae=err.mean(0).tolist(),hold_mae=hold.mean(0).tolist(),model_p95=np.quantile(err,.95,axis=0).tolist(),prediction_out_of_gripper_range=int(((p[:,6]<0)|(p[:,6]>1)).sum())))
 totals[str(step)]={'frames':count,'model_mae':(sums[0]/count).tolist(),'hold_mae':(sums[1]/count).tolist()}
report={'semantics':'Open-loop recorded observations; hold baseline uses current measured state as action; not closed-loop rollout','totals':totals,'episodes':rows}
(evaldir/'baseline_comparison.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
