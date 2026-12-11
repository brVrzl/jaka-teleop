"""Pinned official LeRobot ACT model, DH seven-channel offline trial training."""
import argparse,collections,importlib.metadata,json,math,os,random,time
from pathlib import Path
import h5py,numpy as np,torch
from torch.utils.data import Dataset,DataLoader
from lerobot.configs.types import FeatureType,PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
ROOT=Path(os.environ.get('JAKA_DATASET_ROOT',Path(__file__).resolve().parents[2]/'data/act7_first'))
CAMERAS=('workspace','wrist')
class Episodes(Dataset):
 def __init__(self,items,stats):
  self.items=items;self.ends=np.cumsum([x['rows'] for x in items]);self.handles=collections.OrderedDict();self.sm=np.array(stats['state']['mean'],dtype=np.float32);self.ss=np.maximum(stats['state']['std'],.01).astype(np.float32);self.am=np.array(stats['action']['mean'],dtype=np.float32);self.ast=np.maximum(stats['action']['std'],.01).astype(np.float32)
 def __len__(self):return int(self.ends[-1])
 def __getitem__(self,index):
  ep=int(np.searchsorted(self.ends,index,side='right'));i=int(index-(self.ends[ep-1] if ep else 0));n=self.items[ep]['rows'];path=self.items[ep]['hdf5']
  if path not in self.handles:
   if len(self.handles)>=4:self.handles.popitem(last=False)[1].close()
   self.handles[path]=h5py.File(path,'r')
  self.handles.move_to_end(path);f=self.handles[path];a=f['action'][i:min(i+60,n)];valid=len(a);a=np.pad(a,((0,60-valid),(0,0)),mode='edge')
  out={'observation.state':((f['observations/qpos'][i]-self.sm)/self.ss).astype(np.float32),'action':((a-self.am)/self.ast).astype(np.float32),'action_is_pad':np.arange(60)>=valid}
  for role in CAMERAS:out['observation.images.'+role]=f['observations/images/'+role][i].transpose(2,0,1).copy()
  return out
 def close(self):
  for f in self.handles.values():f.close()
  self.handles.clear()
def workers_init(i):torch.set_num_threads(1)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=100000);ap.add_argument('--batch-size',type=int,default=16);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
 assert importlib.metadata.version('lerobot')=='0.6.2','LeRobot version mismatch';assert torch.cuda.is_available(),'CUDA unavailable'
 torch.manual_seed(20261201);np.random.seed(20261201);random.seed(20261201);torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 m=json.loads((ROOT/'dataset.json').read_text());splits=json.loads((ROOT/'splits.json').read_text());stats=json.loads((ROOT/'normalization_train_only.json').read_text());lookup={x['source_episode']:x for x in m['episodes']};trainitems=[lookup[x] for x in splits['train']];valitems=[lookup[x] for x in splits['validation']];assert not set(splits['train'])&set(splits['validation'])
 cfg=ACTConfig(input_features={'observation.state':PolicyFeature(type=FeatureType.STATE,shape=(7,)),**{'observation.images.'+r:PolicyFeature(type=FeatureType.VISUAL,shape=(3,480,640)) for r in CAMERAS}},output_features={'action':PolicyFeature(type=FeatureType.ACTION,shape=(7,))},device='cuda',chunk_size=60,n_action_steps=1,pretrained_backbone_weights='ResNet18_Weights.IMAGENET1K_V1',optimizer_lr=1e-5,optimizer_lr_backbone=1e-5,optimizer_weight_decay=1e-4,kl_weight=10.,use_amp=False)
 device=torch.device('cuda');policy=ACTPolicy(cfg).to(device);optimizer=torch.optim.AdamW(policy.get_optim_params(),lr=1e-5,weight_decay=1e-4);train=Episodes(trainitems,stats);val=Episodes(valitems,stats)
 def getloader(data,shuffle,workers):return DataLoader(data,batch_size=args.batch_size,shuffle=shuffle,num_workers=workers,pin_memory=True,drop_last=False,persistent_workers=workers>0,worker_init_fn=workers_init if workers else None,**({"multiprocessing_context":"spawn"} if workers else {}))
 # parent-process read preflight before spawning workers; close all HDF5 handles before fork.
 probe=next(iter(getloader(train,False,0)));train.close();assert probe['observation.state'].shape[1:]==(7,) and probe['action'].shape[1:]==(60,7)
 loader=getloader(train,True,4);vloader=getloader(val,False,2)
 imean=torch.tensor([.485,.456,.406],device=device).view(1,3,1,1);istd=torch.tensor([.229,.224,.225],device=device).view(1,3,1,1)
 def todevice(batch):
  result={}
  for key,value in batch.items():
   value=value.to(device,non_blocking=True)
   if key.startswith('observation.images.'):value=(value.float()/255-imean)/istd
   result[key]=value
  return result
 config={'method':'official_LeRobot_ACT','lerobot':'0.6.2','trial_data':True,'training_steps':args.steps,'batch_size':args.batch_size,'learning_rate':1e-5,'backbone_learning_rate':1e-5,'weight_decay':1e-4,'chunk_size':60,'n_action_steps':1,'grad_clip_norm':10,'use_amp':False,'pretrained_backbone':'ResNet18_Weights.IMAGENET1K_V1','seed':20261201,'train_episodes':len(trainitems),'validation_episodes':len(valitems),'train_frames':len(train),'validation_frames':len(val),'review_counts':m['review_status_counts'],'fps':30,'input_state_dim':7,'output_action_dim':7,'normalization_std_floor':.01,'camera_order':list(CAMERAS),'dataset_manifest':str(ROOT/'dataset.json'),'split':splits,'source_hdf5':[x['hdf5'] for x in trainitems+valitems],'evaluation':'offline teacher-forced windows; not physical rollout'}
 (out/'training_config.json').write_text(json.dumps(config,indent=2));(out/'normalization_train_only.json').write_text(json.dumps(stats,indent=2));(out/'trial_selection.json').write_text(json.dumps(m,indent=2))
 logfile=(out/'metrics.jsonl').open('a',buffering=1)
 def log(record):record['elapsed_s']=time.monotonic()-started;line=json.dumps(record);print(line,flush=True);logfile.write(line+'\n')
 ast=torch.tensor(np.maximum(stats['action']['std'],.01),device=device)
 @torch.no_grad()
 def evaluate(step,limit=None):
  policy.eval();abs_sum=torch.zeros(7,device=device);valid_count=0;norm_sum=0.;seen=0
  for b in vloader:
   b=todevice(b);pred=policy.predict_action_chunk(b);valid=~b['action_is_pad'];error=(pred-b['action']).abs();mask=valid.unsqueeze(-1);assert torch.isfinite(pred).all(),'nonfinite validation prediction';abs_sum+=(error*ast*mask).sum((0,1));valid_count+=int(valid.sum());norm_sum+=float((error*mask).sum());seen+=len(pred)
   if limit and seen>=limit:break
  mae=(abs_sum/max(valid_count,1)).cpu().tolist();record={'event':'validation','step':step,'evaluated_start_frames':seen,'normalized_l1':norm_sum/max(valid_count*7,1),'per_joint_mae_rad':mae[:6],'gripper_mae_normalized':mae[6]};log(record);return record['normalized_l1']
 def checkpoint(step,label):
  target=out/label;tmp=out/(label+'.partial');tmp.mkdir();policy.save_pretrained(tmp/'policy');torch.save({'step':step,'optimizer':optimizer.state_dict(),'torch_rng_state':torch.get_rng_state(),'cuda_rng_state':torch.cuda.get_rng_state_all(),'numpy_rng_state':np.random.get_state(),'python_rng_state':random.getstate()},tmp/'training_state.pt');tmp.rename(target);log({'event':'checkpoint','step':step,'path':str(target)})
 started=time.monotonic();best=float('inf');iterator=iter(loader);bench_start=None;last_step=0;log({'event':'training_start','gpu':torch.cuda.get_device_name(0),'config':config})
 try:
  for step in range(1,args.steps+1):
   try:b=next(iterator)
   except StopIteration:iterator=iter(loader);b=next(iterator)
   b=todevice(b);policy.train();optimizer.zero_grad(set_to_none=True);loss,parts=policy(b);assert torch.isfinite(loss),'nonfinite training loss';loss.backward();grad=torch.nn.utils.clip_grad_norm_(policy.parameters(),10,error_if_nonfinite=True);optimizer.step();last_step=step
   if step==21:torch.cuda.synchronize();bench_start=time.monotonic()
   if step<=3 or step%200==0:log({'event':'train','step':step,'loss':float(loss.detach()),'grad_norm_before_clip':float(grad),**parts})
   if step==100:
    torch.cuda.synchronize();seconds=(time.monotonic()-bench_start)/80;checkpoint(step,'preflight_step_000100');reloaded=ACTPolicy.from_pretrained(out/'preflight_step_000100/policy').to(device);reloaded.eval();policy.eval()
    with torch.no_grad():p1=policy.predict_action_chunk(b);p2=reloaded.predict_action_chunk(b)
    assert p1.shape==p2.shape and torch.allclose(p1,p2,atol=1e-5,rtol=1e-5),'checkpoint roundtrip mismatch';del reloaded;torch.cuda.empty_cache();log({'event':'formal_preflight_pass','step':step,'batch_size':args.batch_size,'seconds_per_step':seconds,'estimated_remaining_train_hours':seconds*(args.steps-step)/3600})
   if step==1000 or step%10000==0 or step==args.steps:
    score=evaluate(step,limit=512 if step==1000 and step<args.steps else None);checkpoint(step,f'step_{step:06d}')
    if score<best:best=score;(out/'best_checkpoint.json').write_text(json.dumps({'step':step,'normalized_l1':score,'path':str(out/f'step_{step:06d}/policy')},indent=2))
  (out/'completed.json').write_text(json.dumps({'steps':last_step,'best_validation_normalized_l1':best,'status':'complete'}));log({'event':'training_complete','steps':last_step})
 except KeyboardInterrupt:
  checkpoint(last_step,f'interrupted_step_{last_step:06d}');log({'event':'operator_interrupted','step':last_step});raise
 finally:logfile.close()
if __name__=='__main__':main()
