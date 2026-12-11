import json
import os
import pytest
from tools.easy_capture_ui import acknowledge_saved_episode, SingleKeyInput
from tools.collect_easy_ready import prepare_confirmed_session
from test_dh_session_preparation import make_session, source_hashes

@pytest.mark.parametrize("command,status", [("s","success"),("f","failure"),("d","discarded")])
def test_acknowledgement_only_after_matching_save(tmp_path,command,status):
    session=make_session(tmp_path)
    episode=session/"episodes/episode_000001"
    meta=json.loads((episode/"episode.json").read_text())
    meta["status"]=status
    (episode/"episode.json").write_text(json.dumps(meta))
    doc={}
    response={"event":"saved","path":str(episode)}
    assert not acknowledge_saved_episode(doc,response,None,session)
    assert not doc
    assert acknowledge_saved_episode(doc,response,(command,123),session)
    assert doc["easy_finish_command"]==command
    assert ("operator_review" in doc)==(command=="s")

def test_wrong_save_path_and_status_rejected(tmp_path):
    session=make_session(tmp_path)
    with pytest.raises(ValueError):
        acknowledge_saved_episode({}, {"event":"saved","path":str(tmp_path)},("s",123),session)
    with pytest.raises(ValueError):
        acknowledge_saved_episode({}, {"event":"saved","path":str(session/"episodes/episode_000001")},("f",123),session)

def test_single_key_pipe_and_eof():
    r,w=os.pipe()
    try:
        os.write(w,b"rs\n")
        os.close(w)
        with os.fdopen(r,"r") as stream:
            keys=SingleKeyInput(stream)
            assert [keys.readline() for _ in range(4)]==["r\n","s\n","\n",""]
    except BaseException:
        raise

def test_confirmed_real_round_exports_seven_dimensional_data(tmp_path):
    session=make_session(tmp_path)
    doc=json.loads((session/"session.json").read_text())
    assert prepare_confirmed_session(session,tmp_path/"derived") is None
    assert not (tmp_path/"derived").exists()
    acknowledge_saved_episode(doc,{"event":"saved","path":str(session/"episodes/episode_000001")},("s",123),session)
    (session/"session.json").write_text(json.dumps(doc))
    before=source_hashes(session)
    run,report=prepare_confirmed_session(session,tmp_path/"derived")
    assert report["training_ready"]
    assert report["successful_episodes"]==1
    import h5py
    with h5py.File(next(run.glob("*.hdf5"))) as f:
        assert f["action"].shape==(2,7)
        assert f["observations/qpos"].shape==(2,7)
    assert source_hashes(session)==before

def test_running_session_cannot_export(tmp_path):
    session=make_session(tmp_path)
    (session/"session.json").write_text(json.dumps({"status":"running"}))
    with pytest.raises(ValueError,match="not closed"):
        prepare_confirmed_session(session,tmp_path/"derived")


def test_record_start_does_not_require_a_gripper_movement():
    import ast
    from pathlib import Path
    source=Path(__file__).resolve().parents[2]/"tools/quest_jaka_collect_dh_easy_ready.py"
    tree=ast.parse(source.read_text(encoding="utf-8"))
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
    calls={n.func.id for n in ast.walk(main) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
    assert "feedback_response_observed" not in calls
    assert "has_successful_dh_command" not in calls
    assert "fresh_native_feedback" in calls
    assert "latest_native" in calls
