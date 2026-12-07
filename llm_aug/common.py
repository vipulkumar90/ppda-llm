"""Shared constants for the LLM-guided augmentation scripts (see docs/llm_aug/LLM_AUGMENTATION_PLAN.md)."""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARAMS_DIR = os.path.join(REPO, "data", "realworld", "wimusim_params")

# Label index -> activity, verified from `target` in the WIMUSim pickles (see docs/llm_aug/LLM_AUG_CHANGELOG.md).
CLASSES = ["walking", "sitting", "lying", "climbing_down",
           "running", "standing", "climbing_up", "jumping"]
# Pickle file names spell activities without underscores.
FILE_ACTIVITY = {c.replace("_", ""): i for i, c in enumerate(CLASSES)}

# Training subjects for simulation, same list as scripts/realworld_ppda_indiv.py (dataset_name == "realworld").
TRAIN_SUBJECTS = [1, 2, 3, 4, 5, 8, 9, 10, 11, 12]

# Joints that ppda.MagnitudeScaling scales, same list as scripts/realworld_ppda_indiv.py (magscale construction).
MAGSCALE_JOINTS = ["PELVIS", "R_SHOULDER", "R_ELBOW", "R_HIP", "R_KNEE",
                   "L_SHOULDER", "L_ELBOW", "L_HIP", "L_KNEE"]
# The subset of MAGSCALE_JOINTS that can change a simulated IMU signal. REALWORLD has sensors only on NECK, PELVIS,
# BELLY and the LEFT arm/leg (P.joint_imu_pairs); the right arm and leg are separate branches of B.child_parent_pairs
# with no sensor below them, so scaling R_SHOULDER/R_ELBOW/R_HIP/R_KNEE never reaches a sensor.
EFFECTIVE_JOINTS = ["PELVIS", "L_SHOULDER", "L_ELBOW", "L_HIP", "L_KNEE"]
