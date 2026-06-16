"""Probe the false-negative margin: how many reachable poses sit at low
n_converged, and what would the detection rate be at smaller seed budgets?

We reconstruct per-pose convergence at n_seeds=20 and, by bootstrapping over
the per-seed outcomes, estimate detection rate at k=4,6,8,12 seeds.
"""
import numpy as np
import franka_ik
from franka_ik.orientation import IKSolver
import pinocchio as pin

fr3 = franka_ik.load_fr3_arm(with_collision=False)
solver = IKSolver(fr3)

N = 200
rng_q = np.random.default_rng(1)
qstars = rng_q.uniform(fr3.lower, fr3.upper, size=(N, fr3.nq))

# For each pose run a LARGE number of seeds and record per-seed converged bool,
# so we can estimate p(converge|seed) and detection rate at any k.
M = 40  # seeds per pose for probability estimation
per_pose_p = np.zeros(N)
for i in range(N):
    pos, R = fr3.tcp_pose(qstars[i])
    target = pin.SE3(R, pos)
    rng = np.random.default_rng(77_000 + i)
    c = 0
    for _ in range(M):
        q0 = rng.uniform(fr3.lower, fr3.upper)
        _, conv = solver.solve(q0, target)
        c += int(conv)
    per_pose_p[i] = c / M

# detection rate at k seeds = mean over poses of [1 - (1-p)^k]
print("per-seed convergence prob: mean=%.3f median=%.3f min=%.3f  frac(p<0.1)=%.1f%%  frac(p==0)=%.1f%%"
      % (per_pose_p.mean(), np.median(per_pose_p), per_pose_p.min(),
         100*np.mean(per_pose_p < 0.1), 100*np.mean(per_pose_p == 0)))
for k in (4, 6, 8, 12, 16, 20, 24):
    det = np.mean(1 - (1 - per_pose_p) ** k)
    # worst-case poses: expected miss prob
    worst_miss = np.max((1 - per_pose_p) ** k)
    print(f"  k={k:2d}: expected detection={100*det:.2f}%  worst-pose miss prob={100*worst_miss:.2f}%")

low = np.sort(per_pose_p)[:10]
print("10 lowest per-seed probs:", np.round(low, 3))
