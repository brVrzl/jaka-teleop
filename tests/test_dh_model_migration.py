from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import pytest
import tempfile
import shutil
from dataclasses import replace
from quest_jaka_sim import ReplayConfig, SharedJakaTargetGenerator

CONFIG=Path("configs/sim/quest_xrobo_dh8.yaml")

def test_dh_model_replaces_rh56_and_preserves_arm_collision_geometry():
    old=ET.parse("assets/jaka_rh56_visual_coacd.xml").getroot()
    new=ET.parse("assets/jaka_dh_8ms.xml").getroot()
    for body in old.findall(".//body"):
        name=body.get("name", "")
        if name.startswith("jaka_"):
            actual=new.find(".//body[@name='"+name+"']")
            assert actual is not None
            assert actual.attrib==body.attrib
            assert [g.attrib for g in actual.findall("geom")]==[g.attrib for g in body.findall("geom")]
    assert not any(e.get("name", "").startswith("rh56_") for e in new.iter())
    assert new.find("worldbody/geom[@name='floor']").get("pos")=="0 0 -0.04"
    assert new.find(".//geom[@name='jaka_dh_housing']").get("contype", "1")!="0"

@pytest.fixture
def native_model():
    # MuJoCo Windows native file loading requires an ASCII model path.
    with tempfile.TemporaryDirectory(prefix="dh-model-") as directory:
        assets=Path(directory)/"assets"
        shutil.copytree("assets", assets)
        yield assets/"jaka_dh_8ms.xml"

def test_dh_generator_uses_dh_tcp_and_keeps_collision_rejection(native_model):
    config=replace(ReplayConfig.load(CONFIG),mjcf_path=native_model)
    generator=SharedJakaTargetGenerator(config)
    assert mujoco.mj_id2name(generator.model,mujoco.mjtObj.mjOBJ_BODY,generator.palm_body_id)=="jaka_dh_tcp"
    generator.synchronize_authoritative_arm_joints(list(config.initial_arm_joints_rad))
    before=generator.model.geom_pos.copy()
    try:
        floor=mujoco.mj_name2id(generator.model,mujoco.mjtObj.mjOBJ_GEOM,"floor")
        generator.model.geom_pos[floor,2]=10.0
        with pytest.raises(ValueError,match="collision contacts"):
            generator.synchronize_authoritative_arm_joints(list(config.initial_arm_joints_rad))
    finally:
        generator.model.geom_pos[:]=before
