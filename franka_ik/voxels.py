"""Voxelize an end-effector point cloud into a workspace map.

Groups samples into cubic voxels and, per voxel, reports a metric's
best/median/worst plus the sample count. The three most useful maps:

  * **best**   — is there at least one good posture here?
  * **median** — are most postures here healthy?
  * **count**  — how much redundancy / sampling density. NOTE: under uniform
    joint sampling the count is the pushforward density of forward kinematics,
    which is itself manipulability-weighted — so it correlates with the metric
    maps by construction and under-samples the workspace boundary. Read it as
    "preimage volume", not independent redundancy.
"""
from __future__ import annotations

import numpy as np


def aggregate_voxels(
    positions: np.ndarray,
    metric: np.ndarray,
    resolution: float = 0.04,
    mask: np.ndarray | None = None,
) -> dict:
    """Aggregate ``metric`` over voxels of ``positions``.

    Args:
        positions: ``(N, 3)`` end-effector positions.
        metric: ``(N,)`` scalar per sample (e.g. ``sigma_min_linear``).
        resolution: voxel edge length in metres.
        mask: optional ``(N,)`` bool selecting samples to include
            (e.g. ``~in_collision`` and/or ``np.isfinite(metric)``).

    Returns a dict of parallel arrays over ``M`` occupied voxels:
        ``center`` (M,3), ``count`` (M,), ``best``/``median``/``worst`` (M,),
        ``ijk`` (M,3) integer voxel indices.
    """
    positions = np.asarray(positions, float)
    metric = np.asarray(metric, float)

    if mask is None:
        mask = np.isfinite(metric)
    else:
        mask = np.asarray(mask, bool) & np.isfinite(metric)

    pos = positions[mask]
    met = metric[mask]
    if len(pos) == 0:
        empty = np.empty((0,))
        return {
            "center": np.empty((0, 3)),
            "ijk": np.empty((0, 3), dtype=np.int64),
            "count": empty.astype(np.int64),
            "best": empty,
            "median": empty,
            "worst": empty,
        }

    ijk = np.floor(pos / resolution).astype(np.int64)
    keys, inv = np.unique(ijk, axis=0, return_inverse=True)
    inv = inv.ravel()
    m = len(keys)

    count = np.bincount(inv, minlength=m).astype(np.int64)
    best = np.full(m, -np.inf)
    worst = np.full(m, np.inf)
    np.maximum.at(best, inv, met)
    np.minimum.at(worst, inv, met)

    # per-voxel median via a single sort over group ids
    order = np.argsort(inv, kind="stable")
    inv_sorted = inv[order]
    met_sorted = met[order]
    starts = np.searchsorted(inv_sorted, np.arange(m), side="left")
    ends = np.searchsorted(inv_sorted, np.arange(m), side="right")
    median = np.array([np.median(met_sorted[s:e]) for s, e in zip(starts, ends)])

    centers = (keys.astype(float) + 0.5) * resolution
    return {
        "center": centers,
        "ijk": keys,
        "count": count,
        "best": best,
        "median": median,
        "worst": worst,
    }


def classify_thresholds(metric: np.ndarray, percentiles=(5, 20, 50, 80)) -> dict:
    """Empirical classification thresholds from the metric's own distribution.

    Returns ``{p05, p20, p50, p80}`` (keyed by the given percentiles). Prefer
    this over universal magic numbers — the right cutoff depends on Jacobian
    frame, tool offset, and units, which differ per model.
    """
    finite = metric[np.isfinite(metric)]
    vals = np.percentile(finite, percentiles)
    return {f"p{int(p):02d}": float(v) for p, v in zip(percentiles, vals)}
