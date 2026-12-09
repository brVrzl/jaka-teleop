"""DH input authorization; no hardware or SDK imports."""
import struct
from types import SimpleNamespace
import pytest
from tools import dh_xrobo_trigger as module

class Sender:
    def __init__(self): self.packets=[]
    def setblocking(self, value): pass
    def sendto(self, data, path): self.packets.append(struct.unpack("<Qq",data))
    def close(self): pass

def setup(monkeypatch, tmp_path):
    sender=Sender()
    monkeypatch.setattr(module,"socket",SimpleNamespace(
        socket=lambda *args: sender, AF_UNIX=1, SOCK_DGRAM=2))
    worker=module._DhTriggerWorker(tmp_path/"dh.sock")
    controller={"grip":1.0,"trigger":0.0,"secondaryButton":False}
    source=SimpleNamespace(session_generation=1,received_ns=1_000_000,
        frame={"right_controller":controller},preview_rejection=lambda now: None)
    session=SimpleNamespace(arm_clutch=SimpleNamespace(
        state=SimpleNamespace(value="engaged"),stale_after_ns=150_000_000))
    return worker,sender,source,session,controller

def test_trigger_open_close_and_grip_release(monkeypatch,tmp_path):
    worker,sender,source,session,controller=setup(monkeypatch,tmp_path)
    worker.update(source,1_000_001,session)
    assert sender.packets[-1]==(151_000_000,1000)
    controller["trigger"]=1.0
    worker.update(source,1_000_002,session)
    assert sender.packets[-1]==(151_000_000,0)
    controller["grip"]=0.0
    worker.update(source,1_000_003,session)
    assert sender.packets[-1]==(0,-1)
    assert not worker.gate.active

@pytest.mark.parametrize("reason",["stale","disengaged","secondary","generation"])
def test_invalidated_input_requires_trigger_release(monkeypatch,tmp_path,reason):
    worker,sender,source,session,controller=setup(monkeypatch,tmp_path)
    worker.update(source,1_000_001,session)
    controller["trigger"]=1.0
    if reason=="stale": source.preview_rejection=lambda now: "callback_stale"
    elif reason=="disengaged": session.arm_clutch.state.value="disengaged"
    elif reason=="secondary": controller["secondaryButton"]=True
    else: source.session_generation+=1
    worker.update(source,1_000_002,session)
    assert sender.packets[-1]==(0,-1)
    source.preview_rejection=lambda now: None
    session.arm_clutch.state.value="engaged"
    controller["secondaryButton"]=False
    worker.update(source,1_000_003,session)
    assert sender.packets[-1]==(0,-1)
    controller["trigger"]=0.0
    worker.update(source,1_000_004,session)
    assert sender.packets[-1]==(151_000_000,1000)
