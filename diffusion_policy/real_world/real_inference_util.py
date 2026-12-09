from typing import Dict, List, Tuple
import numpy as np
import torch

# Inputs of a UWLab RGB DAgger student (exported/policy.pt), in the order it was trained on.
STUDENT_PROPRIO_KEYS = ('last_arm_action', 'last_gripper_action', 'arm_joint_pos', 'end_effector_pose')
STUDENT_IMAGE_KEYS = ('side_rgb', 'wrist_rgb')
STUDENT_IMAGE_RESOLUTION = (224, 224)  # (width, height)


def get_student_obs(
        env_obs: Dict[str, np.ndarray],
        device: torch.device,
        ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Latest RealEnv observation as the student's inputs.

    Returns:
        proprio: (1, 19) previous raw action, arm joint positions and wrist_3_link pose in the base frame.
        images: [side, wrist], each (1, 3, H, W) float32 RGB in [0, 1].
    """
    def to_tensor(x):
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0).to(device)

    proprio = np.concatenate([env_obs[key][-1] for key in STUDENT_PROPRIO_KEYS])
    images = [np.moveaxis(env_obs[key][-1], -1, 0) for key in STUDENT_IMAGE_KEYS]
    return to_tensor(proprio), [to_tensor(image) for image in images]
