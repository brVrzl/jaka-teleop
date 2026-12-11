"""Full executor through real native fake backend, never --hardware."""
import json,os,sys,tempfile,threading,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import yaml
import act_dh_physical_rollout as ex

ROOT=ex.ROOT;os.chdir(ROOT)
selected=json.loads((Path.home()/'.cache/embodied-hand-lab/health-repair-20261127-selected.json').read_text())
original=ex._native_arguments
original_apply=ex.JakaAcceptedJointTargetAdapter.apply_joint_position
def dry_args(*a,**kw):
    args=original(*a,**kw)
    args.remove('--hardware');args[args.index('--mode')+1]='joint-teleop-dry-run'
    for key in ('--control-cpu','--control-realtime-priority'):
        i=args.index(key);del args[i:i+2]
    assert '--hardware' not in args and args[args.index('--mode')+1]=='joint-teleop-dry-run'
    return args

for scenario in ('valid','expired'):
    with tempfile.TemporaryDirectory(prefix='dh7-v4-fake-') as tmp:
        p=Path(tmp);control=p/'control';control.mkdir()
        doc=yaml.safe_load((ROOT/'configs/data_collection/xrobo_dh8_capture_verified.yaml').read_text())
        doc['runtime']['worker']=selected['worker'];cfg=p/'runtime.yaml';cfg.write_text(yaml.safe_dump(doc))
        stop=threading.Event()
        publication_timestamps=[]
        def traced_apply(adapter,joints,**kwargs):
            publication_timestamps.append(kwargs.get('processing_ns',time.monotonic_ns()))
            return original_apply(adapter,joints,**kwargs)
        def feed():
            started=time.monotonic()
            while not stop.is_set():
                if scenario=='expired' and time.monotonic()-started>1.:return
                stamp=time.monotonic_ns()
                dh_target=.25 if time.monotonic()-started<.8 else .75
                r=dict(input_ns=stamp,dh_query_ns=stamp-1,state=[0]*6+[1.],command_authority=False,
                       action_chunk_raw=np.tile([.01,0,0,0,0,0,dh_target],(60,1)).tolist())
                f=p/'prediction.tmp';f.write_text(json.dumps(r));f.replace(p/'prediction_latest.json');time.sleep(.05)
        t=threading.Thread(target=feed);t.start()
        try:
            with patch.object(ex.JakaAcceptedJointTargetAdapter,'apply_joint_position',traced_apply),patch.object(ex,'_native_arguments',dry_args),patch.object(ex,'_require_realtime_priority_limit'),patch.object(ex,'_configure_cpu_isolation'),patch.object(ex,'_validate_control_cpu'),patch.dict(os.environ,{'ACT7_SHADOW_DIR':str(p),'ACT7_TRIAL_DURATION_SEC':'2'}),patch.object(sys,'argv',['executor','--runtime-config',str(cfg),'--xrobo-raw-log',str(control/'quest.raw.jsonl'),'--dh-gripper']):
                rc=ex.main()
        finally:stop.set();t.join()
        report=json.loads((p/'execution_summary.json').read_text());metrics=json.loads((control/'act_dh.native_metrics.json').read_text())
        assert metrics['mode']=='quest_joint_teleop_fake',metrics
        assert report['command_count']>0,report
        assert all(b>a for a,b in zip(publication_timestamps,publication_timestamps[1:])),publication_timestamps
        if scenario=='valid':assert rc==0 and report['outcome']=='duration_complete',report
        else:assert rc==2 and 'expired' in report.get('error',''),report
        assert metrics['error_code']==0,metrics
        events=[]
        for line in (control/'act_dh.native_cycles.jsonl').read_text().splitlines():
            value=json.loads(line).get('dh_position',-1)
            if value>=0 and (not events or value!=events[-1]):events.append(value)
        if scenario=='valid':assert events==[1000,0,1000],events
        assert all(x in (0,1000) for x in events),events
        print('NATIVE_DH_ACK_SEQUENCE',scenario,events,flush=True)
        print('V4_NATIVE_FAKE_'+scenario.upper()+'=PASS',json.dumps(report),flush=True)
print('HARDWARE_COMMANDS_SENT=0')
