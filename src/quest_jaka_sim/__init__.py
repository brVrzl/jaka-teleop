"""Quest/JAKA public API with lazy imports.

Simulation dependencies are loaded only when their exported symbols
are explicitly accessed. Input-only modules remain independently importable.
"""

from importlib import import_module as _import_module

_EXPORTS = {'AcceptedArmTarget': ('.output', 'AcceptedArmTarget'),
 'AcceptedTargetDiagnostics': ('teleoperation.accepted_target',
                               'AcceptedTargetDiagnostics'),
 'AcceptedTcpPose': ('teleoperation.accepted_target', 'AcceptedTcpPose'),
 'AnalogClutchSample': ('.clutch', 'AnalogClutchSample'),
 'AnalogHoldToRun': ('.clutch', 'AnalogHoldToRun'),
 'ArmClutchMachine': ('.clutch', 'ArmClutchMachine'),
 'ArmClutchState': ('.clutch', 'ArmClutchState'),
 'ArmControlTickResult': ('.smooth_session', 'ArmControlTickResult'),
 'ArmOutputMode': ('.output', 'ArmOutputMode'),
 'ClutchAction': ('.clutch', 'ClutchAction'),
 'CompositeArmTargetAdapter': ('.output', 'CompositeArmTargetAdapter'),
 'DEFAULT_PHYSICAL_RH56_CALIBRATION': ('.physical_hand_config',
                                       'DEFAULT_PHYSICAL_RH56_CALIBRATION'),
 'FeasibilityLimits': ('.simulation', 'FeasibilityLimits'),
 'FeasibilityReason': ('.simulation', 'FeasibilityReason'),
 'HandClutchMachine': ('.clutch', 'HandClutchMachine'),
 'HandClutchState': ('.clutch', 'HandClutchState'),
 'HandRetargetCalibration': ('.hand_retarget', 'HandRetargetCalibration'),
 'HandRetargeter': ('.hand_retarget', 'HandRetargeter'),
 'InspireRetargetResult': ('.hand_retarget', 'InspireRetargetResult'),
 'JakaEquivalent125HzMujocoAdapter': ('.output', 'JakaEquivalent125HzMujocoAdapter'),
 'JakaMujocoSimulation': ('.simulation', 'JakaMujocoSimulation'),
 'LatchedHeadYawArmMapper': ('.precision_mapping', 'LatchedHeadYawArmMapper'),
 'MappingRejection': ('.mapping', 'MappingRejection'),
 'MujocoArmTargetAdapter': ('.output', 'MujocoArmTargetAdapter'),
 'ProjectRh56Retargeter': ('.hand_retarget', 'ProjectRh56Retargeter'),
 'ProvisionalMappingConfig': ('.mapping', 'ProvisionalMappingConfig'),
 'ProvisionalOperatorToRobotMapper': ('.mapping', 'ProvisionalOperatorToRobotMapper'),
 'QuestHandSkeleton': ('.hand_retarget', 'QuestHandSkeleton'),
 'QuestJakaReplaySession': ('.simulation', 'QuestJakaReplaySession'),
 'RecordingArmTargetAdapter': ('.output', 'RecordingArmTargetAdapter'),
 'ReplayConfig': ('.simulation', 'ReplayConfig'),
 'Se3FilterProfile': ('.smooth_operator', 'Se3FilterProfile'),
 'SharedJakaTargetGenerator': ('.simulation', 'SharedJakaTargetGenerator'),
 'SmoothQuestJakaSession': ('.smooth_session', 'SmoothQuestJakaSession'),
 'gravity_aligned_head_yaw': ('.precision_mapping', 'gravity_aligned_head_yaw'),
 'with_physical_rh56_retarget': ('.physical_hand_config',
                                 'with_physical_rh56_retarget')}

__all__ = ['FeasibilityLimits', 'FeasibilityReason', 'JakaMujocoSimulation', 'SharedJakaTargetGenerator', 'HandRetargetCalibration', 'HandRetargeter', 'InspireRetargetResult', 'MappingRejection', 'ProvisionalMappingConfig', 'ProvisionalOperatorToRobotMapper', 'QuestJakaReplaySession', 'QuestHandSkeleton', 'ReplayConfig', 'Se3FilterProfile', 'SmoothQuestJakaSession', 'ArmControlTickResult', 'AcceptedArmTarget', 'ArmOutputMode', 'AcceptedTargetDiagnostics', 'AcceptedTcpPose', 'CompositeArmTargetAdapter', 'JakaEquivalent125HzMujocoAdapter', 'MujocoArmTargetAdapter', 'RecordingArmTargetAdapter', 'ProjectRh56Retargeter', 'AnalogClutchSample', 'AnalogHoldToRun', 'ArmClutchMachine', 'ArmClutchState', 'ClutchAction', 'HandClutchMachine', 'HandClutchState', 'LatchedHeadYawArmMapper', 'gravity_aligned_head_yaw', 'DEFAULT_PHYSICAL_RH56_CALIBRATION', 'with_physical_rh56_retarget']


def __getattr__(name: str):
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from exc

    module = _import_module(module_name, __name__)
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
