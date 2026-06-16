#!/usr/bin/env python3
"""Probe the two unknowns for phase 2: headless plotting + Pink multi-seed IK."""
import sys

import numpy as np

sys.path.insert(0, "/home/ben/franka_ik_analysis")

# --- 1. matplotlib headless ------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter([0, 1, 2], [0, 1, 0], [0, 1, 2], c=[1, 2, 3])
    fig.savefig("/tmp/mpl_test.png", dpi=80)
    plt.close(fig)
    print("matplotlib OK:", matplotlib.__version__)
except Exception as e:
    print("matplotlib FAILED:", repr(e))

# --- 2. Pink multi-seed IK on the reduced model ----------------------------
import pinocchio as pin  # noqa: E402
import pink  # noqa: E402
import pink.tasks  # noqa: E402

from franka_ik import load_fr3_arm, HOME_Q  # noqa: E402

print("pink:", getattr(pink, "__version__", "?"))

fr3 = load_fr3_arm(with_collision=True)
model, data = fr3.model, fr3.data

# Reachable target = FK of HOME_Q
pin.framesForwardKinematics(model, data, HOME_Q)
target = pin.SE3(data.oMf[fr3.tcp_frame_id].rotation.copy(),
                 data.oMf[fr3.tcp_frame_id].translation.copy())
print("target xyz:", np.round(target.translation, 3))


def solve(q0, target, max_iters=300, dt=0.1, pos_tol=1e-4, ori_tol=1e-3):
    cfg = pink.Configuration(model, data, np.asarray(q0, float).copy())
    task = pink.tasks.FrameTask(
        "fr3_robotiq_tcp", position_cost=1.0, orientation_cost=1.0, lm_damping=1.0
    )
    task.set_target(target)
    for it in range(max_iters):
        vel = pink.solve_ik(cfg, [task], dt, solver="daqp", damping=1e-12,
                            safety_break=False)
        cfg.integrate_inplace(vel, dt)
        err = task.compute_error(cfg)
        if np.linalg.norm(err[:3]) < pos_tol and np.linalg.norm(err[3:]) < ori_tol:
            return np.asarray(cfg.q).copy(), True, it
    return np.asarray(cfg.q).copy(), False, max_iters


rng = np.random.default_rng(0)
import time
t0 = time.time()
results = []
for s in range(12):
    q0 = rng.uniform(fr3.lower, fr3.upper)
    q, conv, it = solve(q0, target)
    results.append((q, conv, it))
    print(f"  seed {s:2d}: conv={conv} iters={it:3d} q={np.round(q, 2)}")
dt_total = time.time() - t0
nconv = sum(c for _, c, _ in results)
print(f"converged {nconv}/12 in {dt_total:.2f}s ({dt_total/12*1000:.1f} ms/solve)")

# distinct postures among converged
conv_qs = [q for q, c, _ in results if c]
clusters = []
for q in conv_qs:
    if not any(np.max(np.abs(q - c)) < 0.1 for c in clusters):
        clusters.append(q)
print("distinct postures:", len(clusters))
