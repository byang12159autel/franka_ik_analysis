#!/usr/bin/env python3
"""Tune Pink offline-IK settings: convergence on a KNOWN-reachable target."""
import sys
import time

import numpy as np

sys.path.insert(0, "/home/ben/franka_ik_analysis")

import pinocchio as pin
import pink
import pink.limits
import pink.tasks

from franka_ik import load_fr3_arm, HOME_Q

fr3 = load_fr3_arm(with_collision=False)
model, data = fr3.model, fr3.data

pin.framesForwardKinematics(model, data, HOME_Q)
T = data.oMf[fr3.tcp_frame_id]
target = pin.SE3(T.rotation.copy(), T.translation.copy())


def solve(q0, lm_damping, dt, use_limits, max_iters=200, pos_tol=1e-4, ori_tol=1e-3):
    cfg = pink.Configuration(model, data, np.asarray(q0, float).copy())
    task = pink.tasks.FrameTask("fr3_robotiq_tcp", position_cost=1.0,
                                orientation_cost=1.0, lm_damping=lm_damping)
    task.set_target(target)
    limits = [pink.limits.ConfigurationLimit(model)] if use_limits else None
    for it in range(max_iters):
        vel = pink.solve_ik(cfg, [task], dt, solver="daqp", damping=1e-12,
                            limits=limits, safety_break=False)
        cfg.integrate_inplace(vel, dt)
        err = task.compute_error(cfg)
        if np.linalg.norm(err[:3]) < pos_tol and np.linalg.norm(err[3:]) < ori_tol:
            return True, it
    return False, max_iters


N = 24
seeds = np.random.default_rng(0).uniform(fr3.lower, fr3.upper, size=(N, 7))
for lm in (1e-2, 1e-4, 1e-6):
    for dt in (0.5, 1.0):
        for lim in (True, False):
            t0 = time.time()
            res = [solve(s, lm, dt, lim) for s in seeds]
            nconv = sum(c for c, _ in res)
            avg_it = np.mean([i for c, i in res if c]) if nconv else 0
            el = time.time() - t0
            print(f"lm={lm:<6g} dt={dt} limits={int(lim)}  "
                  f"conv={nconv:2d}/{N}  avg_iters={avg_it:5.1f}  "
                  f"{el/N*1000:5.1f}ms/solve")
