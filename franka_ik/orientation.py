"""Orientation-conditioned reachability + quality via multi-seed Pink IK.

Pure joint-space sampling smears all orientations together, so a voxel can look
excellent even if your *required* gripper orientation is hard there. This module
asks the question that actually matters for manipulation: at position X, with
gripper orientation class C, is the pose reachable, how much posture redundancy
is there, and how good are the reachable solutions?

It runs Pink's actual differential-IK QP (the same solver the eventual IK system
uses) from several random seeds per target. Per-seed convergence to a specific
6-DOF pose is only ~30% (orientation local minima), so multiple seeds are
essential — with 12 seeds a reachable pose is found ~98% of the time.

Convention: the gripper *approach* axis is the TCP frame's +z.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pinocchio as pin
import pink
import pink.limits
import pink.tasks

from .model import TCP_FRAME, FR3Model


def _rot_from_z(z_dir, x_hint=(1.0, 0.0, 0.0)) -> np.ndarray:
    """Rotation whose +z column is ``z_dir`` (the gripper approach axis)."""
    z = np.asarray(z_dir, float)
    z = z / np.linalg.norm(z)
    x_hint = np.asarray(x_hint, float)
    if abs(float(np.dot(z, x_hint))) > 0.95:
        x_hint = np.array([0.0, 1.0, 0.0])
    x = x_hint - np.dot(x_hint, z) * z
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


# Default gripper-orientation classes (target TCP rotation in the world frame).
ORIENTATION_CLASSES: dict[str, np.ndarray] = {
    "down": _rot_from_z([0, 0, -1]),     # approach straight down (top-down grasp)
    "forward": _rot_from_z([1, 0, 0]),   # approach horizontally, away from base
    "up": _rot_from_z([0, 0, 1]),        # approach straight up
    "side_left": _rot_from_z([0, 1, 0]),  # approach horizontally toward +y
}


@dataclass
class IKSolver:
    """A configured offline Pink IK solve (multi-iteration to convergence)."""

    fr3: FR3Model
    lm_damping: float = 1e-4
    dt: float = 1.0
    max_iters: int = 100
    pos_tol: float = 1e-4
    ori_tol: float = 1e-3
    use_limits: bool = True

    def __post_init__(self):
        self._limits = (
            [pink.limits.ConfigurationLimit(self.fr3.model)] if self.use_limits else None
        )

    def solve(self, q0: np.ndarray, target: "pin.SE3"):
        """Return (q, converged) for one seed."""
        model, data = self.fr3.model, self.fr3.data
        cfg = pink.Configuration(model, data, np.asarray(q0, float).copy())
        task = pink.tasks.FrameTask(
            TCP_FRAME, position_cost=1.0, orientation_cost=1.0,
            lm_damping=self.lm_damping,
        )
        task.set_target(target)
        for _ in range(self.max_iters):
            vel = pink.solve_ik(
                cfg, [task], self.dt, solver="daqp", damping=1e-12,
                limits=self._limits, safety_break=False,
            )
            cfg.integrate_inplace(vel, self.dt)
            err = task.compute_error(cfg)
            if (np.linalg.norm(err[:3]) < self.pos_tol
                    and np.linalg.norm(err[3:]) < self.ori_tol):
                return np.asarray(cfg.q).copy(), True
        return np.asarray(cfg.q).copy(), False


def analyze_pose(
    fr3: FR3Model,
    solver: IKSolver,
    position: np.ndarray,
    rotation: np.ndarray,
    n_seeds: int = 12,
    rng: np.random.Generator | None = None,
    posture_tol: float = 0.1,
) -> dict:
    """Multi-seed IK for one (position, orientation) target; summarize quality."""
    if rng is None:
        rng = np.random.default_rng(0)
    target = pin.SE3(np.asarray(rotation, float), np.asarray(position, float))

    sols: list[np.ndarray] = []
    for _ in range(n_seeds):
        q0 = rng.uniform(fr3.lower, fr3.upper)
        q, converged = solver.solve(q0, target)
        if converged:
            sols.append(q)

    # distinct postures: greedy L-inf clustering of converged joint configs
    clusters: list[np.ndarray] = []
    for q in sols:
        if not any(np.max(np.abs(q - c)) < posture_tol for c in clusters):
            clusters.append(q)

    # quality over collision-free solutions
    free_sigma, free_manip, free_margin, free_q = [], [], [], []
    for q in sols:
        if fr3.collides(q):
            continue
        m = fr3.metrics(q)
        free_sigma.append(m["sigma_min_linear"])
        free_manip.append(m["manipulability"])
        lo, hi = fr3.lower, fr3.upper
        rng_ = hi - lo
        free_margin.append(float(np.min(np.minimum((q - lo) / rng_, (hi - q) / rng_))))
        free_q.append(q)

    has_free = len(free_q) > 0
    best_i = int(np.argmax(free_sigma)) if has_free else -1
    return {
        "position": np.asarray(position, float),
        "reachable": len(sols) > 0,
        "n_converged": len(sols),
        "n_distinct": len(clusters),
        "n_collision_free": len(free_q),
        "best_sigma_min_linear": float(free_sigma[best_i]) if has_free else np.nan,
        "median_sigma_min_linear": float(np.median(free_sigma)) if has_free else np.nan,
        "best_manipulability": float(max(free_manip)) if has_free else np.nan,
        "best_joint_margin": float(max(free_margin)) if has_free else np.nan,
        "best_q": free_q[best_i] if has_free else (sols[0] if sols else None),
    }


def analyze_orientation_workspace(
    fr3: FR3Model,
    positions: np.ndarray,
    orientation_classes: dict[str, np.ndarray] | None = None,
    n_seeds: int = 12,
    seed: int = 0,
    solver: IKSolver | None = None,
    progress=None,
) -> dict[str, list[dict]]:
    """Run orientation-conditioned analysis over a set of target positions.

    Returns ``{class_name: [per-position result dicts]}``.
    """
    if orientation_classes is None:
        orientation_classes = ORIENTATION_CLASSES
    if solver is None:
        solver = IKSolver(fr3)
    rng = np.random.default_rng(seed)
    positions = np.asarray(positions, float)

    results: dict[str, list[dict]] = {name: [] for name in orientation_classes}
    total = len(orientation_classes) * len(positions)
    done = 0
    for name, R in orientation_classes.items():
        for p in positions:
            results[name].append(analyze_pose(fr3, solver, p, R, n_seeds=n_seeds, rng=rng))
            done += 1
            if progress and done % progress == 0:
                print(f"  {done}/{total} (class={name})", flush=True)
    return results
