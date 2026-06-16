"""Jacobian-based posture-quality metrics.

The Jacobian is assumed to be a pinocchio frame Jacobian in
``LOCAL_WORLD_ALIGNED`` reference, so rows 0:3 are linear (translational,
metres) and rows 3:6 are angular (rad). This matches the position obtained
from ``data.oMf[frame].translation``.

Headline metric: ``sigma_min_linear`` — the smallest singular value of the
translational block. It directly measures the worst-case Cartesian translation
weakness and, unlike the full 6D index, has clean units (it is not polluted by
mixing metres with radians).
"""
from __future__ import annotations

import numpy as np


def singularity_metrics(J: np.ndarray) -> dict[str, float]:
    """Singular-value metrics for a 6xN spatial frame Jacobian."""
    sv = np.linalg.svd(J, compute_uv=False)
    lin = np.linalg.svd(J[:3, :], compute_uv=False)
    ang = np.linalg.svd(J[3:, :], compute_uv=False)

    sigma_max = float(sv[0])
    sigma_min = float(sv[-1])
    condition = sigma_max / sigma_min if sigma_min > 1e-12 else np.inf

    # Yoshikawa manipulability = sqrt(det(J J^T)) = product of singular values.
    # NOTE: for the full 6D Jacobian this mixes m and rad units, so treat its
    # absolute value as a *relative within-this-model* signal only.
    manipulability = float(np.prod(sv))

    return {
        "sigma_min_full": sigma_min,
        "sigma_max_full": sigma_max,
        "sigma_min_linear": float(lin[-1]),
        "sigma_min_angular": float(ang[-1]),
        "condition_full": float(condition),
        "manipulability": manipulability,
    }


def joint_limit_margin(q: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Smallest normalized distance to any joint limit.

    ``0.0`` = at a limit, ``0.5`` = centered. Joints with non-finite or
    degenerate ranges are ignored.
    """
    ranges = upper - lower
    valid = np.isfinite(lower) & np.isfinite(upper) & (ranges > 1e-8)
    if not np.any(valid):
        return float("nan")
    lower_margin = (q[valid] - lower[valid]) / ranges[valid]
    upper_margin = (upper[valid] - q[valid]) / ranges[valid]
    return float(np.min(np.minimum(lower_margin, upper_margin)))
