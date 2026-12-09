import numpy as np
import pytest
from motion_input import Pose6D
from quest_jaka_sim import ReplayConfig, LatchedHeadYawArmMapper, Se3FilterProfile
from quest_jaka_sim.se3 import rotvec_to_quaternion_xyzw, quaternion_to_matrix

@pytest.mark.parametrize("axis", [0,1,2])
@pytest.mark.parametrize("tool_angle", [0.0,1.0])
def test_dh_translation_and_spatial_rotation_follow_previous_axes(axis,tool_angle):
    config=ReplayConfig.load("configs/sim/quest_xrobo_dh8.yaml")
    profile=Se3FilterProfile("axis-test",1000.,0.,1.,1000.,0.,1.,1.)
    mapper=LatchedHeadYawArmMapper(config.mapping,profile,rotation_frame="head_horizontal")
    identity=Pose6D((0.,0.,0.),(0.,0.,0.,1.))
    robot=Pose6D((.2,.2,.4),rotvec_to_quaternion_xyzw((0.,0.,tool_angle)))
    mapper.capture(wrist=identity,head=identity,robot_tcp=robot,timestamp_ns=1_000_000_000)
    delta=np.eye(3)[axis]*.02
    moved=mapper.target(Pose6D(tuple(delta),rotvec_to_quaternion_xyzw(delta)),timestamp_ns=1_020_000_000)
    basis=np.asarray(((1.,0.,0.),(0.,0.,-1.),(0.,1.,0.)))
    expected=basis@np.eye(3)[axis]
    translation=np.asarray(moved.position_m)-np.asarray(robot.position_m)
    assert np.dot(translation/np.linalg.norm(translation),expected)>.99999
    assert np.linalg.norm(translation)==pytest.approx(.02,abs=.0003)
    spatial=quaternion_to_matrix(moved.orientation_xyzw)@quaternion_to_matrix(robot.orientation_xyzw).T
    rotation_axis=np.asarray((spatial[2,1]-spatial[1,2],spatial[0,2]-spatial[2,0],spatial[1,0]-spatial[0,1]))
    assert np.dot(rotation_axis/np.linalg.norm(rotation_axis),expected)>.99999
