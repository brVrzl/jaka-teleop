import json
from pathlib import Path
from collections import Counter
import numpy as np
base=Path.home()/'data/jaka_dh_episodes'
for name in ('session_20261129_201954_49134','session_20261129_205350_72300','session_20261130_011157_212577','session_20261130_011252_213146'):
 p=base/name/'control';paths=list(p.glob('*.events.jsonl'))
 if len(paths)!=1:continue
 rows=[json.loads(s) for s in paths[0].open()];accepted=[r for r in rows if r.get('accepted') is True and r.get('output_applied') is True]
 print('COMPARE',name,'events',len(rows),'accepted',len(accepted),'reasons',dict(Counter(r.get('reason') for r in rows)))
 for key in ('control_tick_wall_ms','ik_solve_wall_ms','position_error_m','rotation_error_rad','input_age_s','wrist_age_s'):
  v=[r[key] for r in rows if isinstance(r.get(key),(int,float))]
  if v:print('STAT',key,dict(p50=float(np.median(v)),p99=float(np.percentile(v,99)),max=float(max(v))))
 example=next((r for r in rows if r.get('reason')=='IK_POSITION_FAILED'),None)
 if example:print('IK_FAILURE_FIELDS',{k:v for k,v in example.items() if ('ik' in k or 'error' in k or k in ('desired_tcp','filtered_mapped_tcp','current_arm_target')) and v is not None})
 for f in p.glob('*.summary.json'):
  try:m=json.loads(f.read_text())
  except ValueError:continue
  print('PYTIMING',m.get('outer_tick_stage_timing_ms',m.get('outer_tick_stage_timing')))
  print('CONFIG_AND_COUNTS',{k:m.get(k) for k in ('native_status_every_cycles','run_output_joint_velocity_limits_rad_s','quest_input_recovery_count','arm_clutch_pause_count','shared_config','native_worker','stop_reason')})
