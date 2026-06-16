#!/usr/bin/env python3
"""Render the analysis figures to out/figures/*.png.

    ./run.sh scripts/make_plots.py
    ./run.sh scripts/make_plots.py --samples out/samples_200k.npz --orientation out/orientation.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from franka_ik import load_fr3_arm  # noqa: E402
from franka_ik import viz  # noqa: E402


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", default="out/samples_200k.npz")
    ap.add_argument("--orientation", default="out/orientation.npz")
    ap.add_argument("--outdir", default="out/figures")
    ap.add_argument("--n-rep", type=int, default=5, help="# representative configs")
    args = ap.parse_args()

    outdir = _resolve(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    s = {k: v for k, v in np.load(_resolve(args.samples)).items()}
    valid = ~s["in_collision"] & np.isfinite(s["sigma_min_linear"])
    written = []

    written.append(viz.plot_ee_cloud(
        s["position"], s["sigma_min_linear"], outdir / "ee_cloud_sigma_linear.png",
        label="translational σ_min", title="EE cloud — translational σ_min",
        mask=valid))
    written.append(viz.plot_ee_cloud(
        s["position"], s["joint_limit_margin"], outdir / "ee_cloud_joint_margin.png",
        label="joint-limit margin", title="EE cloud — joint-limit margin",
        mask=valid, cmap="plasma"))
    written.append(viz.plot_voxel_count(
        s["voxel_center"], s["voxel_count"], outdir / "voxel_count.png"))
    written.append(viz.plot_histograms(s, outdir / "sigma_histograms.png"))

    # representative configs (need the model for FK / ellipsoids)
    fr3 = load_fr3_arm(with_collision=False)
    sig = np.where(valid, s["sigma_min_linear"], np.nan)
    order = np.argsort(sig)  # NaNs sort last
    order = order[np.isfinite(sig[order])]
    n = args.n_rep
    best_q = s["q"][order[-n:][::-1]]
    worst_q = s["q"][order[:n]]
    written.append(viz.plot_configs(
        fr3, best_q, outdir / "configs_best.png", title=f"Top {n} σ_lin configs"))
    written.append(viz.plot_configs(
        fr3, worst_q, outdir / "configs_worst.png",
        title=f"Bottom {n} non-singular σ_lin configs"))

    ori_path = _resolve(args.orientation)
    if ori_path.exists():
        o = {k: v for k, v in np.load(ori_path, allow_pickle=False).items()}
        written.append(viz.plot_orientation_maps(
            o, outdir / "orientation_best_sigma.png",
            metric="best_sigma_min_linear"))
        written.append(viz.plot_orientation_maps(
            o, outdir / "orientation_n_distinct.png", metric="n_distinct"))
    else:
        print(f"(skipping orientation maps — {ori_path} not found)")

    print("wrote:")
    for p in written:
        print(f"  {p}")


if __name__ == "__main__":
    main()
