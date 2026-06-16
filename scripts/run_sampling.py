#!/usr/bin/env python3
"""Run the FR3 workspace sampler and save results + a voxel map.

Run via the wrapper (uses avantbot's pinocchio env)::

    ./run.sh --n 200000 --resolution 0.04 --out out/samples.npz

or directly inside an env that has pinocchio + hppfcl::

    python scripts/run_sampling.py --n 5000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from franka_ik import aggregate_voxels, load_fr3_arm, sample_workspace  # noqa: E402
from franka_ik.voxels import classify_thresholds  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=200_000, help="number of samples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frame", default="tcp", choices=["tcp", "flange"])
    ap.add_argument("--resolution", type=float, default=0.04, help="voxel edge (m)")
    ap.add_argument("--no-collision", action="store_true", help="skip self-collision")
    ap.add_argument("--out", default="out/samples.npz")
    args = ap.parse_args()

    print(f"loading FR3 arm (collision={'off' if args.no_collision else 'on'})...")
    fr3 = load_fr3_arm(with_collision=not args.no_collision)
    print(
        f"  reduced nq={fr3.nq}  collision_pairs={fr3.n_collision_pairs}  "
        f"tcp_frame_id={fr3.tcp_frame_id}"
    )

    print(f"sampling {args.n:,} configs...")
    s = sample_workspace(
        fr3, n=args.n, seed=args.seed, frame=args.frame,
        check_collision=not args.no_collision,
    )

    n = args.n
    ncol = int(s["in_collision"].sum())
    free = ~s["in_collision"]
    sl = s["sigma_min_linear"]
    valid = free & np.isfinite(sl)

    print("\n=== SUMMARY ===")
    print(f"  samples:            {n:,}")
    print(f"  self-collisions:    {ncol:,} ({100 * ncol / n:.1f}%)")
    print(f"  valid (free+finite):{int(valid.sum()):,}")
    print(f"  elapsed:            {s['meta']['elapsed_s']:.1f}s "
          f"({n / s['meta']['elapsed_s']:,.0f}/s)")

    if valid.any():
        for key in ("sigma_min_linear", "sigma_min_angular", "sigma_min_full", "manipulability"):
            v = s[key][valid]
            print(f"  {key:18s} min={v.min():.4g} med={np.median(v):.4g} max={v.max():.4g}")
        thr = classify_thresholds(sl[valid])
        print(f"  sigma_min_linear classification cutoffs (p05/p20/p50/p80): "
              f"{thr['p05']:.4g} / {thr['p20']:.4g} / {thr['p50']:.4g} / {thr['p80']:.4g}")

    vox = aggregate_voxels(s["position"], sl, resolution=args.resolution, mask=valid)
    print(f"\n  occupied voxels @ {args.resolution * 100:.0f}cm: {len(vox['count']):,}")
    if len(vox["count"]):
        print(f"  voxel sample-count: min={vox['count'].min()} "
              f"med={int(np.median(vox['count']))} max={vox['count'].max()}")

    # Resolve relative output paths against the project root, not the CWD
    # (run.sh runs from avantbot's dir to pick up its pinocchio env).
    out = Path(args.out)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        q=s["q"],
        position=s["position"],
        in_collision=s["in_collision"],
        joint_limit_margin=s["joint_limit_margin"],
        sigma_min_full=s["sigma_min_full"],
        sigma_max_full=s["sigma_max_full"],
        sigma_min_linear=s["sigma_min_linear"],
        sigma_min_angular=s["sigma_min_angular"],
        manipulability=s["manipulability"],
        condition_full=s["condition_full"],
        voxel_center=vox["center"],
        voxel_count=vox["count"],
        voxel_best=vox["best"],
        voxel_median=vox["median"],
        voxel_worst=vox["worst"],
        voxel_resolution=args.resolution,
        lower=s["meta"]["lower"],
        upper=s["meta"]["upper"],
    )
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
