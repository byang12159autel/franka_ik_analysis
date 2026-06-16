"""Load the FR3 as a reduced 7-DOF arm pinocchio model with self-collision.

Mirrors the model the avantbot Pink solver builds (``pin.buildModelFromUrdf``
on the same FR3+Robotiq URDF) but:

  * locks the 6 movable gripper joints, leaving a clean ``nq == nv == 7`` arm
    whose joint order maps 1:1 to ``fr3_joint1..7`` and whose position limits
    are all finite (the raw model's nq is 17 — the Robotiq continuous joints
    use a cos/sin parametrization with infinite limits, which breaks uniform
    sampling; locking removes them);
  * carries an arm-only self-collision model (gripper geometry ignored per the
    analysis spec) with the SRDF-derived disabled-pair list.

All of this was verified empirically against pinocchio 2.7.0 + hppfcl 2.4.4.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pinocchio as pin

from .metrics import singularity_metrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_URDF = MODELS_DIR / "fr3_arm.urdf"

ARM_JOINTS = tuple(f"fr3_joint{i}" for i in range(1, 8))
GRIPPER_JOINTS_TO_LOCK = (
    "robotiq_85_left_knuckle_joint",
    "robotiq_85_right_knuckle_joint",
    "robotiq_85_left_inner_knuckle_joint",
    "robotiq_85_right_inner_knuckle_joint",
    "robotiq_85_left_finger_tip_joint",
    "robotiq_85_right_finger_tip_joint",
)
TCP_FRAME = "fr3_robotiq_tcp"   # canonical grasp point (survives gripper lock)
FLANGE_FRAME = "fr3_link8"      # wrist flange fallback

# Standard FR3 "ready" pose, in-limits. Use this for any home/baseline/viz
# config: note pin.neutral() returns q=0, which VIOLATES FR3's asymmetric
# joint4 (∈[-3.08,-0.12]) and joint6 (∈[0.44,4.62]) limits and is therefore
# not a reachable pose.
HOME_Q = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])

# Self-collision pairs disabled by the franka_arm SRDF, as (arm-link index)
# tuples. Adjacent links plus curated "Never"/"Default" pairs. After removing
# these from the C(8,2)=28 link0..link7 pairs, 8 active pairs remain — they
# catch the wrist (link5/6/7) folding back toward the base/shoulder (link0/1/2).
SRDF_DISABLED_PAIRS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7),   # adjacent
    (0, 2), (0, 3), (0, 4), (1, 3), (1, 4), (2, 4), (2, 6),   # never / default
    (3, 5), (3, 6), (3, 7), (4, 6), (4, 7), (5, 7),
)


@dataclass
class FR3Model:
    """A loaded, reduced FR3 arm ready for sampling."""

    model: "pin.Model"
    data: "pin.Data"
    collision_model: object | None
    collision_data: object | None
    tcp_frame_id: int
    flange_frame_id: int
    lower: np.ndarray
    upper: np.ndarray
    n_collision_pairs: int

    @property
    def nq(self) -> int:
        return self.model.nq

    def frame_id(self, which: str = "tcp") -> int:
        if which == "tcp":
            return self.tcp_frame_id
        if which in ("flange", "link8"):
            return self.flange_frame_id
        if self.model.existFrame(which):
            return self.model.getFrameId(which)
        raise ValueError(f"unknown frame: {which!r}")

    # -- single-config queries (not perf-critical; sampler.py inlines these) --

    def collides(self, q) -> bool:
        """True if config ``q`` self-collides under the arm-only pair set."""
        if self.collision_model is None:
            return False
        return bool(pin.computeCollisions(
            self.model, self.data, self.collision_model, self.collision_data,
            np.asarray(q, float), True,
        ))

    def jacobian(self, q, frame: str = "tcp") -> np.ndarray:
        """6x7 LOCAL_WORLD_ALIGNED frame Jacobian at ``q``."""
        fid = self.frame_id(frame)
        q = np.asarray(q, float)
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return pin.getFrameJacobian(
            self.model, self.data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )

    def metrics(self, q, frame: str = "tcp") -> dict:
        """Singular-value metrics at ``q`` (see metrics.singularity_metrics)."""
        return singularity_metrics(self.jacobian(q, frame))

    def tcp_pose(self, q, frame: str = "tcp"):
        """(position, rotation) of the frame at ``q``."""
        fid = self.frame_id(frame)
        pin.framesForwardKinematics(self.model, self.data, np.asarray(q, float))
        T = self.data.oMf[fid]
        return np.array(T.translation), np.array(T.rotation)

    def link_positions(self, q) -> np.ndarray:
        """World positions tracing the kinematic chain (base->joints->TCP).

        For stick-figure visualization; shape ``(njoints+1, 3)``.
        """
        q = np.asarray(q, float)
        pin.framesForwardKinematics(self.model, self.data, q)
        pts = [np.zeros(3)]  # base at origin
        for j in range(1, self.model.njoints):
            pts.append(np.array(self.data.oMi[j].translation))
        pts.append(np.array(self.data.oMf[self.tcp_frame_id].translation))
        return np.array(pts)


def _arm_geom_index(collision_model, link_idx: int):
    """Geometry-object index for the collision geom on fr3_link{link_idx}."""
    target = f"fr3_link{link_idx}"
    for gi, go in enumerate(collision_model.geometryObjects):
        if go.name.startswith(target) and (
            go.name == target or go.name[len(target):].startswith("_")
        ):
            return gi
    return None


def _add_arm_collision_pairs(collision_model) -> int:
    """Add the curated arm-arm self-collision pairs; return how many."""
    geom_of = {i: _arm_geom_index(collision_model, i) for i in range(8)}
    missing = [i for i, g in geom_of.items() if g is None]
    if missing:
        raise RuntimeError(f"arm collision geoms not found for links {missing}")

    disabled = set()
    for a, b in SRDF_DISABLED_PAIRS:
        disabled.add(frozenset((geom_of[a], geom_of[b])))

    # Explicitly add only the curated set: pinocchio 2.7's StdVec_CollisionPair
    # has no clear(), so we never addAllCollisionPairs() then prune.
    arm = sorted(geom_of.values())
    added = 0
    for ii in range(len(arm)):
        for jj in range(ii + 1, len(arm)):
            gi, gj = arm[ii], arm[jj]
            if frozenset((gi, gj)) in disabled:
                continue
            collision_model.addCollisionPair(pin.CollisionPair(gi, gj))
            added += 1
    return added


def load_fr3_arm(urdf_path: str | Path = DEFAULT_URDF, with_collision: bool = True) -> FR3Model:
    """Build the reduced 7-DOF FR3 arm model (and arm-only collision model)."""
    urdf_path = Path(urdf_path)
    if not urdf_path.exists():
        raise FileNotFoundError(
            f"{urdf_path} not found — run scripts/build_model.py first"
        )

    full = pin.buildModelFromUrdf(str(urdf_path))
    lock_ids = [full.getJointId(n) for n in GRIPPER_JOINTS_TO_LOCK if full.existJointName(n)]
    q_ref = pin.neutral(full)

    if with_collision:
        collision_full = pin.buildGeomFromUrdf(
            full, str(urdf_path), pin.GeometryType.COLLISION,
            package_dirs=[str(MODELS_DIR)],
        )
        reduced, geoms = pin.buildReducedModel(full, [collision_full], lock_ids, q_ref)
        reduced_collision = geoms[0]
        n_pairs = _add_arm_collision_pairs(reduced_collision)
        reduced_collision_data = reduced_collision.createData()  # AFTER pairs added
    else:
        reduced = pin.buildReducedModel(full, lock_ids, q_ref)
        reduced_collision = None
        reduced_collision_data = None
        n_pairs = 0

    if reduced.nq != 7:
        raise RuntimeError(f"reduced nq={reduced.nq}, expected 7 (gripper lock failed)")

    lo = np.asarray(reduced.lowerPositionLimit, dtype=float)
    hi = np.asarray(reduced.upperPositionLimit, dtype=float)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise RuntimeError("reduced model has non-finite joint limits")

    if not reduced.existFrame(TCP_FRAME):
        raise RuntimeError(f"TCP frame {TCP_FRAME!r} missing from reduced model")
    tcp_id = reduced.getFrameId(TCP_FRAME)
    flange_id = reduced.getFrameId(FLANGE_FRAME) if reduced.existFrame(FLANGE_FRAME) else tcp_id

    return FR3Model(
        model=reduced,
        data=reduced.createData(),
        collision_model=reduced_collision,
        collision_data=reduced_collision_data,
        tcp_frame_id=tcp_id,
        flange_frame_id=flange_id,
        lower=lo,
        upper=hi,
        n_collision_pairs=n_pairs,
    )
