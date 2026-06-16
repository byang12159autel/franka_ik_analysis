#!/usr/bin/env python3
"""Orientation-conditioned reachability/quality analysis (multi-seed Pink IK).

Targets a set of positions (subsampled from the forward-analysis reachable
cloud) with each fixed gripper-orientation class, and reports per-class
reachability, posture redundancy, and quality.

    ./run.sh scripts/run_orientation.py --n-positions 400 --n-seeds 12
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from franka_ik import load_fr3_arm  # noqa: E402
from franka_ik.orientation import (  # noqa: E402
    ORIENTATION_CLASSES,
    IKSolver,
    analyze_orientation_workspace,
)


def load_target_positions(samples_path: Path, n: int, seed: int) -> np.ndarray:
    d = np.load(samples_path)
    pos = d["position"]
    free = ~d["in_collision"] & np.isfinite(pos).all(axis=1)
    pos = pos[free]
    rng = np.random.default_rng(seed)
    if len(pos) > n:
        idx = rng.choice(len(pos), size=n, replace=False)
        pos = pos[idx]
    return pos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", default="out/samples_200k.npz",
                    help="forward-analysis npz to draw target positions from")
    ap.add_argument("--n-positions", type=int, default=400)
    ap.add_argument("--n-seeds", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out/orientation.npz")
    args = ap.parse_args()

    samples_path = Path(args.samples)
    if not samples_path.is_absolute():
        samples_path = PROJECT_ROOT / samples_path

    print("loading FR3 arm + target positions...")
    fr3 = load_fr3_arm(with_collision=True)
    positions = load_target_positions(samples_path, args.n_positions, args.seed)
    classes = ORIENTATION_CLASSES
    print(f"  {len(positions)} positions x {len(classes)} orientations "
          f"x {args.n_seeds} seeds = {len(positions) * len(classes) * args.n_seeds:,} IK solves")

    solver = IKSolver(fr3)
    t0 = time.time()
    results = analyze_orientation_workspace(
        fr3, positions, classes, n_seeds=args.n_seeds, seed=args.seed,
        solver=solver, progress=max(1, len(positions) // 4),
    )
    elapsed = time.time() - t0
    print(f"done in {elapsed:.1f}s")

    # --- summary + pack to arrays -----------------------------------------
    npz: dict[str, np.ndarray] = {}
    print("\n=== ORIENTATION SUMMARY (per class) ===")
    print(f"{'class':12s} {'reach%':>7s} {'free%':>7s} {'n_distinct':>11s} {'best_sig':>9s}")
    for name, rows in results.items():
        pos = np.array([r["position"] for r in rows])
        reachable = np.array([r["reachable"] for r in rows])
        n_conv = np.array([r["n_converged"] for r in rows])
        n_distinct = np.array([r["n_distinct"] for r in rows])
        n_free = np.array([r["n_collision_free"] for r in rows])
        best_sig = np.array([r["best_sigma_min_linear"] for r in rows])
        med_sig = np.array([r["median_sigma_min_linear"] for r in rows])
        best_manip = np.array([r["best_manipulability"] for r in rows])
        best_margin = np.array([r["best_joint_margin"] for r in rows])
        best_q = np.array([
            r["best_q"] if r["best_q"] is not None else np.full(7, np.nan) for r in rows
        ])

        npz[f"{name}__position"] = pos
        npz[f"{name}__reachable"] = reachable
        npz[f"{name}__n_converged"] = n_conv
        npz[f"{name}__n_distinct"] = n_distinct
        npz[f"{name}__n_collision_free"] = n_free
        npz[f"{name}__best_sigma_min_linear"] = best_sig
        npz[f"{name}__median_sigma_min_linear"] = med_sig
        npz[f"{name}__best_manipulability"] = best_manip
        npz[f"{name}__best_joint_margin"] = best_margin
        npz[f"{name}__best_q"] = best_q

        reach_pct = 100 * reachable.mean()
        free_among_reach = (n_free[reachable] > 0).mean() * 100 if reachable.any() else 0.0
        mean_distinct = n_distinct[reachable].mean() if reachable.any() else 0.0
        med_best_sig = np.nanmedian(best_sig) if np.isfinite(best_sig).any() else np.nan
        print(f"{name:12s} {reach_pct:6.1f}% {free_among_reach:6.1f}% "
              f"{mean_distinct:11.2f} {med_best_sig:9.4g}")

    out = Path(args.out)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, class_names=np.array(list(classes.keys())), **npz)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
