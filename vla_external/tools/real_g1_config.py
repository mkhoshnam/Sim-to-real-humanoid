"""REAL_G1 modality config, identical to the one stored in nvidia/GR00T-N1.7-3B processor_config.json
(real_g1_relative_eef_relative_joints). Registered under the pretrain tag so fine-tuning reuses the pretrained
G1 state encoder / action decoder (embodiment id 25). Our dataset: scripts/vla/build_dataset.py (pick_place repo)."""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

R, A = ActionRepresentation.RELATIVE, ActionRepresentation.ABSOLUTE
EEF, J = ActionType.EEF, ActionType.NON_EEF
D, R6 = ActionFormat.DEFAULT, ActionFormat.XYZ_ROT6D
STATE = ["left_wrist_eef_9d", "right_wrist_eef_9d", "left_hand", "right_hand", "left_arm", "right_arm", "waist"]
real_g1 = {
    "video": ModalityConfig(delta_indices=[-20, 0], modality_keys=["ego_view"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=STATE),
    "action": ModalityConfig(
        delta_indices=list(range(40)),
        modality_keys=STATE + ["base_height_command", "navigate_command"],
        action_configs=[
            ActionConfig(rep=R, type=EEF, format=R6, state_key="left_wrist_eef_9d"),
            ActionConfig(rep=R, type=EEF, format=R6, state_key="right_wrist_eef_9d"),
            ActionConfig(rep=A, type=J, format=D, state_key="left_hand"),
            ActionConfig(rep=A, type=J, format=D, state_key="right_hand"),
            ActionConfig(rep=R, type=J, format=D, state_key="left_arm"),
            ActionConfig(rep=R, type=J, format=D, state_key="right_arm"),
            ActionConfig(rep=A, type=J, format=D, state_key="waist"),
            ActionConfig(rep=A, type=J, format=D, state_key="base_height_command"),
            ActionConfig(rep=A, type=J, format=D, state_key="navigate_command"),
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}
register_modality_config(real_g1, embodiment_tag=EmbodimentTag.REAL_G1)
