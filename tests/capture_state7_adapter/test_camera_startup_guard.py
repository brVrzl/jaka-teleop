import json
import queue
import threading
import time
from tools.camera_startup_guard import supervised_camera_recorder


def run(tmp_path, target, attempts=3):
    responses=queue.Queue()
    supervised_camera_recorder("unused", str(tmp_path), "test", "tester",
        queue.Queue(), responses, threading.Event(), settle_s=.04,
        retry_delay_s=0, attempts=attempts, recorder_target=target)
    messages=[]
    while not responses.empty():messages.append(responses.get_nowait())
    return messages,json.loads((tmp_path/"camera_startup_attempts.json").read_text())


def test_retry_waits_for_cleanup_and_does_not_release_false_ready(tmp_path):
    calls=[]
    def target(config,root,task,operator,commands,responses,stop):
        attempt=len(calls)+1
        calls.append("start")
        responses.put({"event":"ready"})
        if attempt==1:
            responses.put({"event":"error","error":"QBUF"})
        else:
            time.sleep(.1)
        calls.append("cleaned")
    messages,history=run(tmp_path,target)
    assert calls==["start","cleaned","start","cleaned"]
    assert [m["event"] for m in messages]==["ready"]
    assert len(history)==2 and history[0]["error"]=="QBUF"
    assert history[1]["readiness_released"]


def test_exhausted_startup_never_releases_readiness(tmp_path):
    def target(config,root,task,operator,commands,responses,stop):
        responses.put({"event":"ready"})
        responses.put({"event":"error","error":"allocation"})
    messages,history=run(tmp_path,target)
    assert len(history)==3
    assert [m["event"] for m in messages]==["error"]
    assert "bounded retries" in messages[0]["error"]


def test_failure_after_ready_is_forwarded_without_restart(tmp_path):
    def target(config,root,task,operator,commands,responses,stop):
        responses.put({"event":"ready"})
        time.sleep(.1)
        responses.put({"event":"error","error":"live capture error"})
    messages,history=run(tmp_path,target)
    assert len(history)==1
    assert [m["event"] for m in messages]==["ready","error"]
    assert messages[1]["error"]=="live capture error"
