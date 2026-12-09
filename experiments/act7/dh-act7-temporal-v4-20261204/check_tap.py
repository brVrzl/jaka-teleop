import sys,time,json,tempfile,os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
sys.path.insert(0,str(Path(os.environ.get('JAKA_PROJECT_ROOT',Path(__file__).resolve().parents[3]))/'src'))
from shadow_tap import Tap
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp); control=p/'control';control.mkdir();now=time.monotonic_ns()
 cache=dict(source='controller_cache',valid=True,sdk_result=0,freshness_verified=False,device_sample_ns=None,initialization=1,grip=1,position_permille=500,query_start_ns=now-2000,query_end_ns=now-1000)
 row=dict(measured_joint_rad=[0.1]*6,measured_at_ns=now-2000,host_monotonic_ns=now-1000,cycle_end_ns=now-1000,dh_cached_feedback=cache)
 (control/'test.native_cycles.jsonl').write_text(json.dumps(row)+'\n')
 class Ref:
  host_monotonic_ns=now
  def snapshot(self):return SimpleNamespace(rgb=np.zeros((480,640,3),np.uint8),host_monotonic_ns=now)
 class Camera:
  @property
  def latest(self):return Ref()
 t=Tap(p);t.offer({k:Camera() for k in ('workspace','wrist')},control)
 for _ in range(100):
  if (p/'latest.npz').exists():break
  time.sleep(.01)
 with np.load(p/'latest.npz') as z:
  assert z['state'].shape==(7,) and z['state'][6]==.5
  assert z['workspace'].shape==(480,640,3)
 old=(p/'latest.npz').stat().st_mtime_ns
 time.sleep(.25);t.offer({k:Camera() for k in ('workspace','wrist')},control);time.sleep(.05)
 assert (p/'latest.npz').stat().st_mtime_ns==old
print('SHADOW_TAP_STATE7_RGB_AND_STALE_REJECTION=PASS')
