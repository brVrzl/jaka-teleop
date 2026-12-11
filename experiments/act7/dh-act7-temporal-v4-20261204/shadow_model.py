import json,time,argparse
from pathlib import Path
import numpy as np,torch
from lerobot.policies.act.modeling_act import ACTPolicy
ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--checkpoint',type=Path,default=Path('/out/run_20261128_042324_17099/step_060000/policy'));ap.add_argument('--normalization',type=Path,default=Path('/out/run_20261128_042324_17099/normalization_train_only.json'));args=ap.parse_args()
stats=json.loads(args.normalization.read_text());torch.set_num_threads(2)
policy=ACTPolicy.from_pretrained(args.checkpoint).cuda().eval()
sm=np.array(stats['state']['mean'],np.float32);ss=np.maximum(stats['state']['std'],.01).astype(np.float32)
am=np.array(stats['action']['mean']);asc=np.maximum(stats['action']['std'],.01)
im=torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1);isd=torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1)
warm={'observation.state':torch.zeros((1,7),device='cuda'),**{'observation.images.'+r:torch.zeros((1,3,480,640),device='cuda') for r in ('workspace','wrist')}}
with torch.no_grad():
 for _ in range(3):
  probe=policy.predict_action_chunk(warm);assert probe.shape==(1,60,7) and torch.isfinite(probe).all()
torch.cuda.synchronize();del warm,probe
log=(args.input/'predictions.jsonl').open('a',buffering=1);last=0
print(f'SHADOW_MODEL_READY COMMAND_AUTHORITY=NONE RATE_TARGET_HZ=10 CHECKPOINT={args.checkpoint} NORMALIZATION={args.normalization}',flush=True)
while not (args.input/'stop').exists():
 try:
  with np.load(args.input/'latest.npz') as z:d={k:z[k].copy() for k in z.files}
 except (FileNotFoundError,ValueError,OSError):time.sleep(.05);continue
 stamp=int(d['timestamp_ns']);now=time.monotonic_ns()
 if stamp==last:time.sleep(.02);continue
 last=stamp
 if not 0<=now-stamp<=200_000_000:continue
 if any(not 0<=stamp-int(t)<=100_000_000 for t in [*d['camera_ns'],d['native_ns'],d['arm_measured_ns'],d['dh_query_ns']]):continue
 state=d['state'];b={'observation.state':torch.from_numpy((state-sm)/ss).unsqueeze(0).cuda()}
 for role in ('workspace','wrist'):
  rgb=d[role];assert rgb.dtype==np.uint8 and rgb.shape==(480,640,3)
  b['observation.images.'+role]=(torch.from_numpy(rgb.transpose(2,0,1).copy()).unsqueeze(0).cuda().float()/255-im)/isd
 torch.cuda.synchronize();start=time.monotonic_ns()
 with torch.no_grad():p=policy.predict_action_chunk(b)[0].cpu().numpy()*asc+am
 torch.cuda.synchronize();end=time.monotonic_ns();assert p.shape==(60,7) and np.isfinite(p).all()
 record=dict(input_ns=stamp,inference_ms=(end-start)/1e6,input_age_at_output_ms=(end-stamp)/1e6,state=state.tolist(),action_chunk_raw=p.tolist(),gripper_out_of_range_count=int(((p[:,6]<0)|(p[:,6]>1)).sum()),command_authority=False,dh_device_freshness_verified=False,camera_ns=d['camera_ns'].tolist(),native_ns=int(d['native_ns']),dh_query_ns=int(d['dh_query_ns']))
 record['arm_measured_ns']=int(d['arm_measured_ns'])
 record['checkpoint']=str(args.checkpoint);record['normalization']=str(args.normalization)
 log.write(json.dumps(record)+'\n')
 temporary=args.input/'prediction_latest.tmp';temporary.write_text(json.dumps(record));temporary.replace(args.input/'prediction_latest.json')
 print('SHADOW_PREDICTION inference_ms=%.1f age_ms=%.1f'%(record['inference_ms'],record['input_age_at_output_ms']),flush=True)
log.close()
