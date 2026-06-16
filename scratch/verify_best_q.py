"""Adversarial verification: does every best_q actually reach its target pose?

For each class C and each non-NaN best_q row:
  target_R = ORIENTATION_CLASSES[C]
  target_pos = <C>__position[row]
  achieved (pos, R) = fr3.tcp_pose(best_q)
  pos_err = ||pos - target_pos||
  ori_err = ||pin.log3(R_achieved.T @ target_R)||
Also count joint-limit violations beyond a small epsilon.
"""
import json

import numpy as np
import pinocchio as pin

from franka_ik import load_fr3_arm
from franka_ik.orientation import ORIENTATION_CLASSES

NPZ = "/home/ben/franka_ik_analysis/out/orientation.npz"

POS_TOL = 2e-3
ORI_TOL = 2e-2
LIMIT_EPS = 1e-6

d = np.load(NPZ, allow_pickle=True)
class_names = [str(c) for c in d["class_names"]]

# sanity: every named class must have a target orientation
for c in class_names:
    assert c in ORIENTATION_CLASSES, f"class {c!r} missing from ORIENTATION_CLASSES"

fr3 = load_fr3_arm(with_collision=False)
lower, upper = np.asarray(fr3.lower, float), np.asarray(fr3.upper, float)

n_checked = 0
max_pos_err = 0.0
max_ori_err = 0.0
n_out_of_limits = 0
issues = []

# cross-check counts: reachable rows should equal non-NaN best_q rows
per_class_report = {}

for c in class_names:
    pos_all = np.asarray(d[f"{c}__position"], float)        # (M,3)
    bq_all = np.asarray(d[f"{c}__best_q"], float)           # (M,7)
    reach_all = np.asarray(d[f"{c}__reachable"]).astype(bool)  # (M,)
    target_R = np.asarray(ORIENTATION_CLASSES[c], float)    # (3,3)

    M = pos_all.shape[0]
    assert bq_all.shape == (M, 7), f"{c}: best_q shape {bq_all.shape}"
    assert reach_all.shape == (M,), f"{c}: reachable shape {reach_all.shape}"

    nan_rows = np.isnan(bq_all).any(axis=1)
    valid_rows = ~nan_rows

    # consistency: reachable flag vs presence of a best_q
    mism_reach_no_q = int(np.sum(reach_all & nan_rows))
    mism_q_no_reach = int(np.sum(~reach_all & valid_rows))
    if mism_reach_no_q:
        issues.append(f"{c}: {mism_reach_no_q} rows reachable=True but best_q is NaN")
    if mism_q_no_reach:
        issues.append(f"{c}: {mism_q_no_reach} rows reachable=False but best_q is finite")

    c_pos_err = []
    c_ori_err = []
    c_lim_viol = 0
    for i in np.where(valid_rows)[0]:
        q = bq_all[i]
        # additional NaN guard already covered; verify finite
        if not np.all(np.isfinite(q)):
            issues.append(f"{c}[{i}]: best_q has non-finite that slipped the NaN filter")
            continue
        target_pos = pos_all[i]

        pos_ach, R_ach = fr3.tcp_pose(q)
        pe = float(np.linalg.norm(pos_ach - target_pos))
        # rotation angle between achieved and target
        oe = float(np.linalg.norm(pin.log3(R_ach.T @ target_R)))

        c_pos_err.append(pe)
        c_ori_err.append(oe)
        n_checked += 1
        max_pos_err = max(max_pos_err, pe)
        max_ori_err = max(max_ori_err, oe)

        viol = np.maximum(lower - q, q - upper)  # >0 means outside
        max_viol = float(np.max(viol))
        if max_viol > LIMIT_EPS:
            c_lim_viol += 1
            n_out_of_limits += 1
            j = int(np.argmax(viol))
            issues.append(
                f"{c}[{i}]: joint{j+1} out of limits by {max_viol:.3e} "
                f"(q={q[j]:.6f}, lo={lower[j]:.6f}, hi={upper[j]:.6f})"
            )

    per_class_report[c] = {
        "M": int(M),
        "n_valid_best_q": int(valid_rows.sum()),
        "n_reachable": int(reach_all.sum()),
        "max_pos_err": max(c_pos_err) if c_pos_err else 0.0,
        "max_ori_err": max(c_ori_err) if c_ori_err else 0.0,
        "n_lim_viol": c_lim_viol,
    }

all_within = (max_pos_err < POS_TOL) and (max_ori_err < ORI_TOL)

if all_within and n_out_of_limits == 0 and not issues:
    verdict = ("PASS: all best_q solutions reach their target pose within tolerance "
               "and respect joint limits")
elif all_within and n_out_of_limits == 0:
    verdict = ("PASS (with notes): poses + limits within tolerance, but consistency "
               "notes were raised")
else:
    verdict = ("FAIL: at least one best_q does NOT reach its target / violates limits "
               "-- 'converged' is lying, RED FLAG")

result = {
    "n_best_q_checked": n_checked,
    "max_position_error_m": max_pos_err,
    "max_orientation_error_rad": max_ori_err,
    "all_within_tol": bool(all_within),
    "n_out_of_limits": n_out_of_limits,
    "verdict": verdict,
    "issues": issues,
}

print("=== PER-CLASS ===")
for c, r in per_class_report.items():
    print(f"{c:12s} M={r['M']:4d} valid_q={r['n_valid_best_q']:4d} "
          f"reach={r['n_reachable']:4d} maxPos={r['max_pos_err']:.3e} "
          f"maxOri={r['max_ori_err']:.3e} limViol={r['n_lim_viol']}")
print("\n=== RESULT ===")
print(json.dumps(result, indent=2))
print("\n=== MACHINE ===")
print("RESULT_JSON_BEGIN")
print(json.dumps(result))
print("RESULT_JSON_END")
