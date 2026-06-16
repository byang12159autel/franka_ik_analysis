"""Random configuration-space sampler over the reduced FR3 arm.

For each uniformly-sampled joint configuration it records the TCP (or flange)
position, self-collision state, normalized joint-limit margin, and — for
collision-free configs — the singular-value metrics of the
``LOCAL_WORLD_ALIGNED`` frame Jacobian.

Colliding samples keep their position and ``in_collision=True`` (so you can map
collision density) but get ``NaN`` metrics; filter with ``~in_collision``.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pinocchio as pin


def sample_workspace(
    fr3,
    n: int = 200_000,
    seed: int = 0,
    frame: str = "tcp",
    check_collision: bool = True,
    progress_every: int = 25_000,
) -> dict:
    """Sample ``n`` random configs; return a dict of parallel numpy arrays."""
    model, data = fr3.model, fr3.data
    cm, cd = fr3.collision_model, fr3.collision_data
    do_col = check_collision and cm is not None
    fid = fr3.frame_id(frame)
    lo, hi = fr3.lower, fr3.upper
    ranges = hi - lo
    valid_lim = np.isfinite(lo) & np.isfinite(hi) & (ranges > 1e-8)
    lwa = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
    rng = np.random.default_rng(seed)

    q_arr = np.empty((n, 7))
    pos = np.full((n, 3), np.nan)
    in_collision = np.zeros(n, dtype=bool)
    jl_margin = np.full(n, np.nan)
    sigma_min_full = np.full(n, np.nan)
    sigma_max_full = np.full(n, np.nan)
    sigma_min_linear = np.full(n, np.nan)
    sigma_min_angular = np.full(n, np.nan)
    manipulability = np.full(n, np.nan)
    condition_full = np.full(n, np.nan)

    t0 = time.time()
    for i in range(n):
        q = rng.uniform(lo, hi)
        q_arr[i] = q

        colliding = False
        if do_col:
            # 6-arg computeCollisions runs FK(q) + geometry placement internally.
            colliding = bool(pin.computeCollisions(model, data, cm, cd, q, True))
            pin.updateFramePlacements(model, data)  # oMf from the FK just done
        else:
            pin.framesForwardKinematics(model, data, q)
        in_collision[i] = colliding
        pos[i] = data.oMf[fid].translation

        lm = (q[valid_lim] - lo[valid_lim]) / ranges[valid_lim]
        um = (hi[valid_lim] - q[valid_lim]) / ranges[valid_lim]
        jl_margin[i] = np.min(np.minimum(lm, um))

        if not colliding:
            pin.computeJointJacobians(model, data, q)
            J = pin.getFrameJacobian(model, data, fid, lwa)
            sv = np.linalg.svd(J, compute_uv=False)
            lin = np.linalg.svd(J[:3, :], compute_uv=False)
            ang = np.linalg.svd(J[3:, :], compute_uv=False)
            sigma_min_full[i] = sv[-1]
            sigma_max_full[i] = sv[0]
            sigma_min_linear[i] = lin[-1]
            sigma_min_angular[i] = ang[-1]
            manipulability[i] = np.prod(sv)
            condition_full[i] = sv[0] / sv[-1] if sv[-1] > 1e-12 else np.inf

        if progress_every and (i + 1) % progress_every == 0:
            rate = (i + 1) / (time.time() - t0)
            ncol = int(in_collision[: i + 1].sum())
            print(
                f"  {i + 1:,}/{n:,}  {rate:,.0f}/s  collisions={ncol:,} "
                f"({100 * ncol / (i + 1):.1f}%)",
                file=sys.stderr,
                flush=True,
            )

    elapsed = time.time() - t0
    return {
        "q": q_arr,
        "position": pos,
        "in_collision": in_collision,
        "joint_limit_margin": jl_margin,
        "sigma_min_full": sigma_min_full,
        "sigma_max_full": sigma_max_full,
        "sigma_min_linear": sigma_min_linear,
        "sigma_min_angular": sigma_min_angular,
        "manipulability": manipulability,
        "condition_full": condition_full,
        "meta": {
            "n": n,
            "seed": seed,
            "frame": frame,
            "check_collision": do_col,
            "n_collision_pairs": fr3.n_collision_pairs,
            "lower": lo,
            "upper": hi,
            "elapsed_s": elapsed,
        },
    }
