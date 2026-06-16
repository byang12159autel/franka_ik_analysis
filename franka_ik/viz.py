"""Matplotlib (headless) visualization for the FR3 workspace analysis.

All functions write a PNG and return the path. Uses the Agg backend so it works
without a display. The robot is drawn as a stick figure (joint origins) since
the migrated model is collision-only — no visual meshes needed.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401,E402


def _equal_aspect_3d(ax, pts: np.ndarray) -> None:
    """Force equal aspect ratio on a 3D axis given the point set."""
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = (mins + maxs) / 2
    radius = float((maxs - mins).max()) / 2 or 0.1
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")


def _subsample(n: int, k: int, seed: int = 0) -> np.ndarray:
    if n <= k:
        return np.arange(n)
    return np.random.default_rng(seed).choice(n, size=k, replace=False)


def plot_ee_cloud(
    positions: np.ndarray,
    values: np.ndarray,
    out_path: str | Path,
    label: str = "value",
    title: str | None = None,
    mask: np.ndarray | None = None,
    max_points: int = 30_000,
    cmap: str = "viridis",
    vlo_pct: float = 2.0,
    vhi_pct: float = 98.0,
) -> Path:
    """3D scatter of EE positions colored by a per-sample scalar."""
    if mask is None:
        mask = np.isfinite(values)
    else:
        mask = np.asarray(mask, bool) & np.isfinite(values)
    pos = positions[mask]
    val = values[mask]
    idx = _subsample(len(pos), max_points)
    pos, val = pos[idx], val[idx]

    vmin, vmax = np.percentile(val, [vlo_pct, vhi_pct])
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=val, s=2, cmap=cmap,
                    vmin=vmin, vmax=vmax, alpha=0.5, linewidths=0)
    fig.colorbar(sc, ax=ax, shrink=0.6, label=label)
    _equal_aspect_3d(ax, pos)
    ax.set_title(title or label)
    ax.view_init(elev=22, azim=-60)
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_voxel_count(
    centers: np.ndarray, counts: np.ndarray, out_path: str | Path,
    max_points: int = 30_000,
) -> Path:
    """3D scatter of occupied voxels colored by log10(sample count)."""
    idx = _subsample(len(centers), max_points)
    c = centers[idx]
    lc = np.log10(counts[idx].astype(float))
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(c[:, 0], c[:, 1], c[:, 2], c=lc, s=6, cmap="magma",
                    alpha=0.6, linewidths=0)
    fig.colorbar(sc, ax=ax, shrink=0.6, label="log10(samples per voxel)")
    _equal_aspect_3d(ax, c)
    ax.set_title("Workspace redundancy (voxel sample count)")
    ax.view_init(elev=22, azim=-60)
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_histograms(samples: dict, out_path: str | Path) -> Path:
    """Histograms of full / linear / angular sigma_min over valid samples."""
    valid = ~samples["in_collision"] & np.isfinite(samples["sigma_min_full"])
    keys = [
        ("sigma_min_full", "full 6D σ_min"),
        ("sigma_min_linear", "translational σ_min"),
        ("sigma_min_angular", "rotational σ_min"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (key, title) in zip(axes, keys):
        v = samples[key][valid]
        ax.hist(v, bins=80, color="steelblue", alpha=0.85)
        for p, ls in [(5, ":"), (50, "-"), (80, "--")]:
            ax.axvline(np.percentile(v, p), color="k", ls=ls, lw=1,
                       label=f"p{p}={np.percentile(v, p):.3f}")
        ax.set_title(title)
        ax.set_xlabel("σ_min")
        ax.legend(fontsize=8)
    fig.suptitle("Singular-value distributions (collision-free samples)")
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def _ellipsoid_axes(Jv: np.ndarray):
    U, s, _ = np.linalg.svd(Jv)
    return U, s


def plot_configs(
    fr3, qs: np.ndarray, out_path: str | Path, title: str = "configs",
    ellipsoid_scale: float = 0.15, ncols: int = 5,
) -> Path:
    """Grid of arm stick figures with the translational manipulability ellipsoid.

    The ellipsoid's shortest axis = the direction Cartesian motion is hardest.
    """
    qs = np.atleast_2d(qs)
    n = len(qs)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(3.2 * ncols, 3.2 * nrows))

    # sphere mesh for ellipsoid surface
    u, v = np.mgrid[0:2 * np.pi:28j, 0:np.pi:16j]
    sx, sy, sz = np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)
    sphere = np.stack([sx.ravel(), sy.ravel(), sz.ravel()])

    for i, q in enumerate(qs):
        ax = fig.add_subplot(nrows, ncols, i + 1, projection="3d")
        pts = fr3.link_positions(q)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", color="0.3", ms=2, lw=1.5)

        J = fr3.jacobian(q)
        U, sv = _ellipsoid_axes(J[:3, :])
        tcp = pts[-1]
        ell = (U @ np.diag(sv) @ sphere) * ellipsoid_scale + tcp[:, None]
        ax.plot_surface(
            ell[0].reshape(sx.shape), ell[1].reshape(sy.shape),
            ell[2].reshape(sz.shape), color="tab:orange", alpha=0.25,
            linewidth=0,
        )
        m = fr3.metrics(q)
        ax.set_title(f"σ_lin={m['sigma_min_linear']:.3f}", fontsize=8)
        _equal_aspect_3d(ax, np.vstack([pts, ell.T]))
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
        ax.view_init(elev=20, azim=-60)

    fig.suptitle(title)
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_orientation_maps(
    orientation_npz: dict, out_path: str | Path, metric: str = "best_sigma_min_linear",
) -> Path:
    """Per-orientation-class 3D scatter colored by a quality metric.

    Unreachable targets are drawn as small grey x's.
    """
    names = [str(x) for x in orientation_npz["class_names"]]
    fig = plt.figure(figsize=(5 * len(names), 4.5), layout="constrained")
    all_pos = np.vstack([orientation_npz[f"{n}__position"] for n in names])
    vals = np.concatenate([orientation_npz[f"{n}__{metric}"] for n in names])
    finite = np.isfinite(vals)
    vmin, vmax = (np.percentile(vals[finite], [5, 95]) if finite.any() else (0, 1))

    for i, name in enumerate(names):
        ax = fig.add_subplot(1, len(names), i + 1, projection="3d")
        pos = orientation_npz[f"{name}__position"]
        reach = orientation_npz[f"{name}__reachable"]
        val = orientation_npz[f"{name}__{metric}"]
        unreached = ~reach
        if unreached.any():
            ax.scatter(pos[unreached, 0], pos[unreached, 1], pos[unreached, 2],
                       c="0.7", marker="x", s=8, alpha=0.5)
        ok = reach & np.isfinite(val)
        if ok.any():
            sc = ax.scatter(pos[ok, 0], pos[ok, 1], pos[ok, 2], c=val[ok], s=10,
                            cmap="viridis", vmin=vmin, vmax=vmax)
            if i == len(names) - 1:
                fig.colorbar(sc, ax=ax, shrink=0.55, label=metric)
        _equal_aspect_3d(ax, all_pos)
        ax.set_title(f"{name}  ({100 * reach.mean():.0f}% reachable)")
        ax.view_init(elev=22, azim=-60)

    fig.suptitle(f"Orientation-conditioned workspace — {metric}")
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
