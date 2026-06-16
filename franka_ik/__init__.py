"""Offline FR3 workspace / manipulability analysis.

Samples the *exact* FR3 arm model that the avantbot Pink IK solver uses
(same URDF, frames, joint ordering, and limits) and analyzes the Jacobian
directly — no IK loop, no Pink ManipulabilityTask required.

Typical use::

    from franka_ik import load_fr3_arm, sample_workspace, aggregate_voxels

    fr3 = load_fr3_arm()
    samples = sample_workspace(fr3, n=200_000)
    voxels = aggregate_voxels(samples["position"], samples["sigma_min_linear"],
                              mask=~samples["in_collision"])
"""
from .model import FR3Model, load_fr3_arm, HOME_Q
from .metrics import singularity_metrics, joint_limit_margin
from .sampler import sample_workspace
from .voxels import aggregate_voxels, classify_thresholds

__all__ = [
    "FR3Model",
    "load_fr3_arm",
    "HOME_Q",
    "singularity_metrics",
    "joint_limit_margin",
    "sample_workspace",
    "aggregate_voxels",
    "classify_thresholds",
]
