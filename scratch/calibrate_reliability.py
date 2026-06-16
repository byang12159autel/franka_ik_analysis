"""Calibrate reliability of the multi-seed reachability detector.

PART A: false-negative / detection rate on DEFINITELY-reachable poses.
PART B: false-positive / rejection rate on DEFINITELY-unreachable poses.
"""
import time

import numpy as np

import franka_ik
from franka_ik.orientation import IKSolver, analyze_pose


def rand_rotation(rng):
    """Uniform random rotation via QR of a Gaussian matrix (det fixed to +1)."""
    A = rng.standard_normal((3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))  # make R diagonal positive -> Haar uniform
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def main():
    fr3 = franka_ik.load_fr3_arm(with_collision=False)
    solver = IKSolver(fr3)

    # ---------------- PART A: detection rate (false-negatives) -------------
    N_A = 200
    rng_q = np.random.default_rng(1)  # config sampler, seed 1 per spec
    qstars = rng_q.uniform(fr3.lower, fr3.upper, size=(N_A, fr3.nq))

    def run_partA(n_seeds, seed_offset=0):
        n_reach = 0
        nconv = []
        # use a deterministic but distinct rng per pose for the IK seeds
        for i in range(N_A):
            pos, R = fr3.tcp_pose(qstars[i])
            rng_ik = np.random.default_rng(10_000 + seed_offset + i)
            res = analyze_pose(fr3, solver, pos, R, n_seeds=n_seeds, rng=rng_ik)
            if res["reachable"]:
                n_reach += 1
            nconv.append(res["n_converged"])
        return n_reach, np.array(nconv)

    t0 = time.time()
    reach12, nconv12 = run_partA(n_seeds=12)
    rate12 = 100.0 * reach12 / N_A
    print(f"[A] n_seeds=12: {reach12}/{N_A} reachable = {rate12:.1f}%  "
          f"(median n_converged={np.median(nconv12):.1f}, "
          f"min={nconv12.min()}, frac0={np.mean(nconv12==0)*100:.1f}%) "
          f"[{time.time()-t0:.0f}s]", flush=True)

    rate20 = None
    nconv20 = None
    # Always also run n_seeds=20 so we can advise on it.
    t0 = time.time()
    reach20, nconv20 = run_partA(n_seeds=20, seed_offset=500_000)
    rate20 = 100.0 * reach20 / N_A
    print(f"[A] n_seeds=20: {reach20}/{N_A} reachable = {rate20:.1f}%  "
          f"(median n_converged={np.median(nconv20):.1f}, "
          f"min={nconv20.min()}, frac0={np.mean(nconv20==0)*100:.1f}%) "
          f"[{time.time()-t0:.0f}s]", flush=True)

    # ---------------- PART B: rejection rate (false-positives) -------------
    N_B = 100
    rng_b = np.random.default_rng(2)
    n_rej = 0
    n_falsepos = 0
    for i in range(N_B):
        # take a random reachable config, get its position direction, push out
        qr = rng_b.uniform(fr3.lower, fr3.upper)
        pos, _ = fr3.tcp_pose(qr)
        d = pos / (np.linalg.norm(pos) + 1e-12)
        far = d * 1.5  # 1.5 m radius, well beyond ~0.85 m FR3 reach
        R = rand_rotation(rng_b)
        rng_ik = np.random.default_rng(900_000 + i)
        res = analyze_pose(fr3, solver, far, R, n_seeds=12, rng=rng_ik)
        if not res["reachable"]:
            n_rej += 1
        else:
            n_falsepos += 1
    rej_pct = 100.0 * n_rej / N_B
    print(f"[B] n_seeds=12: {n_rej}/{N_B} correctly rejected = {rej_pct:.1f}% "
          f"(false-positives={n_falsepos})", flush=True)

    print("=== SUMMARY ===")
    print(f"reachable_detection_rate_pct(12) = {rate12:.2f}")
    print(f"reachable_detection_rate_pct(20) = {rate20:.2f}")
    print(f"unreachable_rejected_pct(12)     = {rej_pct:.2f}")


if __name__ == "__main__":
    main()
