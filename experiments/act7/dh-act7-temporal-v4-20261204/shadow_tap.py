import os,time,json,threading,queue
from pathlib import Path
import numpy as np
SOURCE_INTERVAL_SEC=.1
class Tap:
 def __init__(self,root):
  self.root=Path(root); self.frames={}; self.last=0.; self.q=queue.Queue(1)
  threading.Thread(target=self.write,daemon=True).start()
 def offer(self,cameras,control):
  now=time.monotonic()
  if now-self.last<SOURCE_INTERVAL_SEC or self.q.full(): return
  self.last=now
  try:
   refs={k:c.latest for k,c in cameras.items()}
   if any(v is None for v in refs.values()):return
   packet={k:v.snapshot() for k,v in refs.items()}
   stamp=time.monotonic_ns()
   if any(not 0<=stamp-v.host_monotonic_ns<=100_000_000 for v in packet.values()):return
   self.q.put_nowait((packet,control,stamp))
  except Exception as e: print('SHADOW_TAP_SKIP',str(e),flush=True)
 def write(self):
  from episode_dataset.dh_state import validate_controller_cache
  from episode_dataset.dh_collection import native_time
  while True:
   frames,control,stamp=self.q.get()
   try:
    files=list(Path(control).glob('*.native_cycles.jsonl'))
    if len(files)!=1:continue
    with files[0].open('rb') as f:
     f.seek(0,2);f.seek(max(0,f.tell()-131072));lines=f.read().splitlines()
    row=None
    for line in reversed(lines):
     try:r=json.loads(line)
     except ValueError:continue
     if isinstance(r.get('measured_joint_rad'),list):row=r;break
    if row is None or not 0<=stamp-native_time(row)<=100_000_000:continue
    measured_ns=row.get('measured_at_ns')
    if type(measured_ns) is not int or not 0<=stamp-measured_ns<=100_000_000:continue
    pos=validate_controller_cache(row.get('dh_cached_feedback'),stamp)
    state=np.array([*row['measured_joint_rad'],pos/1000.],dtype=np.float32)
    if state.shape!=(7,) or not np.isfinite(state).all():continue
    dst=self.root/'latest.npz';tmp=self.root/'latest.tmp'
    with tmp.open('wb') as f:np.savez(f,state=state,workspace=frames['workspace'].rgb,wrist=frames['wrist'].rgb,timestamp_ns=stamp,camera_ns=np.array([frames[k].host_monotonic_ns for k in ('workspace','wrist')]),native_ns=native_time(row),arm_measured_ns=measured_ns,dh_query_ns=row['dh_cached_feedback']['query_end_ns'])
    tmp.replace(dst)
   except Exception as e:print('SHADOW_TAP_SKIP',str(e),flush=True)
