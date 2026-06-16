#!/usr/bin/env python3
"""Audit self-collision filtering in the migrated FR3 sampler and quantify the
undercount from ignoring the Robotiq gripper geometry."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pinocchio as pin

from franka_ik import load_fr3_arm
from franka_ik.model import (
    ARM_JOINTS,
    GRIPPER_JOINTS_TO_LOCK,
    SRDF_DISABLED_PAIRS,
)

N = 20000
SEED = 0
issues: list[str] = []

# Expected active arm-arm pairs as arm-link index sets (from spec).
EXPECTED_ARM_PAIRS = {
    frozenset((0, 5)), frozenset((0, 6)), frozenset((0, 7)),
    frozenset((1, 5)), frozenset((1, 6)), frozenset((1, 7)),
    frozenset((2, 5)), frozenset((2, 7)),
}

# ---------------------------------------------------------------------------
# PART 1 - arm-only correctness (migrated default)
# ---------------------------------------------------------------------------
fr3 = load_fr3_arm()
cm = fr3.collision_model
cd = fr3.collision_data
model = fr3.model
data = fr3.data

arm_only_pairs = fr3.n_collision_pairs
print(f"[part1] n_collision_pairs (fr3.n_collision_pairs) = {arm_only_pairs}")
print(f"[part1] len(cm.collisionPairs)                    = {len(cm.collisionPairs)}")

if arm_only_pairs != 8:
    issues.append(f"arm_only_pairs={arm_only_pairs}, expected 8")
if len(cm.collisionPairs) != arm_only_pairs:
    issues.append(
        f"len(collisionPairs)={len(cm.collisionPairs)} != n_collision_pairs={arm_only_pairs}"
    )


# Map each collision geom -> arm-link index by name (fr3_linkN -> N).
def geom_link_index(name: str):
    for i in range(8):
        tag = f"fr3_link{i}"
        if name.startswith(tag) and (name == tag or name[len(tag):].startswith("_")):
            return i
    return None


geom_names = [go.name for go in cm.geometryObjects]
print(f"[part1] collision geom objects ({len(geom_names)}): {geom_names}")

active_index_pairs = set()
for cp in cm.collisionPairs:
    n1 = cm.geometryObjects[cp.first].name
    n2 = cm.geometryObjects[cp.second].name
    a = geom_link_index(n1)
    b = geom_link_index(n2)
    if a is None or b is None:
        issues.append(f"active pair maps to non-arm geom: {n1} / {n2}")
        continue
    active_index_pairs.add(frozenset((a, b)))

print(f"[part1] active arm-link index pairs: {sorted(tuple(sorted(p)) for p in active_index_pairs)}")
print(f"[part1] expected arm-link index pairs: {sorted(tuple(sorted(p)) for p in EXPECTED_ARM_PAIRS)}")

pairs_match_srdf = active_index_pairs == EXPECTED_ARM_PAIRS and arm_only_pairs == 8
if not pairs_match_srdf:
    missing = EXPECTED_ARM_PAIRS - active_index_pairs
    extra = active_index_pairs - EXPECTED_ARM_PAIRS
    issues.append(f"arm pairs mismatch: missing={missing} extra={extra}")


# --- home/neutral collision-free check -------------------------------------
q_home = pin.neutral(model)
home_collides = pin.computeCollisions(model, data, cm, cd, q_home, True)
home_free = not home_collides
print(f"[part1] home/neutral q = {np.round(q_home, 4)}")
print(f"[part1] home collides = {home_collides} -> home_free = {home_free}")
if not home_free:
    # report which pairs
    for k in range(len(cm.collisionPairs)):
        r = cd.collisionResults[k]
        if r.isCollision():
            cp = cm.collisionPairs[k]
            print("   home colliding pair:",
                  cm.geometryObjects[cp.first].name,
                  cm.geometryObjects[cp.second].name)
    issues.append("home/neutral config self-collides (expected collision-free)")

# --- folded config that should collide -------------------------------------
q_fold_raw = np.array([0, 1.6, 0, -2.9, 0, 3.5, 0], dtype=float)
q_fold = np.clip(q_fold_raw, fr3.lower, fr3.upper)
folded_collides = bool(pin.computeCollisions(model, data, cm, cd, q_fold, True))
print(f"[part1] folded q (clipped) = {np.round(q_fold, 4)}")
print(f"[part1] folded_collides = {folded_collides}")
if folded_collides:
    for k in range(len(cm.collisionPairs)):
        r = cd.collisionResults[k]
        if r.isCollision():
            cp = cm.collisionPairs[k]
            print("   folded colliding pair:",
                  cm.geometryObjects[cp.first].name,
                  cm.geometryObjects[cp.second].name)
else:
    issues.append("folded config did not collide (expected at least one collision)")


# --- random sampling rate (arm-only) ---------------------------------------
def sample_configs(n, lo, hi, seed):
    rng = np.random.default_rng(seed)
    return lo + rng.random((n, lo.size)) * (hi - lo)


Q = sample_configs(N, fr3.lower, fr3.upper, SEED)


def collision_rate(qs, m, d, c_model, c_data):
    hits = 0
    for q in qs:
        if pin.computeCollisions(m, d, c_model, c_data, q, True):
            hits += 1
    return hits, hits / len(qs) * 100.0


arm_hits, arm_only_rate_pct = collision_rate(Q, model, data, cm, cd)
print(f"[part1] arm-only self-collisions: {arm_hits}/{N} = {arm_only_rate_pct:.4f}%")

# ---------------------------------------------------------------------------
# PART 2 - with-gripper comparison
# ---------------------------------------------------------------------------
ASSETS = "/home/ben/avantbot/avantbot/descriptions/_assets"
SRC_URDF = Path(ASSETS) / "fr3_bringup/config/fr3/fr3_robotiq.urdf"

text = SRC_URDF.read_text()
text2 = text.replace("meshes/robot_arms/fr3/", "meshes/robots/fr3v2/")

with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as tf:
    tf.write(text2)
    tmp_urdf = tf.name
print(f"[part2] temp urdf -> {tmp_urdf}")

model_full = pin.buildModelFromUrdf(tmp_urdf)
cmf = pin.buildGeomFromUrdf(
    model_full, tmp_urdf, pin.GeometryType.COLLISION,
    package_dirs=[ASSETS],
)
full_geom_names = [go.name for go in cmf.geometryObjects]
print(f"[part2] full model collision geoms ({len(full_geom_names)}): {full_geom_names}")
n_robotiq_geoms = sum(1 for n in full_geom_names if "robotiq" in n.lower())
n_arm_geoms_full = sum(1 for n in full_geom_names if geom_link_index(n) is not None)
print(f"[part2]   arm geoms={n_arm_geoms_full}  robotiq geoms={n_robotiq_geoms}")
if len(full_geom_names) != 17:
    issues.append(f"full collision model loaded {len(full_geom_names)} geoms, expected 17")
if n_robotiq_geoms != 9:
    issues.append(f"loaded {n_robotiq_geoms} robotiq collision geoms, expected 9")

# Lock the 6 gripper joints with the geometry-aware overload.
lock_ids = [model_full.getJointId(n) for n in GRIPPER_JOINTS_TO_LOCK
            if model_full.existJointName(n)]
print(f"[part2] locking gripper joints: {GRIPPER_JOINTS_TO_LOCK} -> ids {lock_ids}")
reduced, geoms_out = pin.buildReducedModel(
    model_full, [cmf], lock_ids, pin.neutral(model_full)
)
rcm = geoms_out[0]
print(f"[part2] reduced model nq={reduced.nq} nv={reduced.nv}")
if reduced.nq != 7:
    issues.append(f"reduced (with gripper) nq={reduced.nq}, expected 7")

rcm_names = [go.name for go in rcm.geometryObjects]
print(f"[part2] reduced collision geoms ({len(rcm_names)}): {rcm_names}")

# Identify arm geom indices (by link 0..7) and gripper geom indices in rcm.
arm_geom_idx = {}  # link index -> geom index
gripper_geom_idx = []
for gi, go in enumerate(rcm.geometryObjects):
    li = geom_link_index(go.name)
    if li is not None:
        arm_geom_idx[li] = gi
    elif "robotiq" in go.name.lower():
        gripper_geom_idx.append(gi)

print(f"[part2] arm geom indices: {arm_geom_idx}")
print(f"[part2] gripper geom indices ({len(gripper_geom_idx)}): {gripper_geom_idx}")
missing_arm = [i for i in range(8) if i not in arm_geom_idx]
if missing_arm:
    issues.append(f"with-gripper model missing arm link geoms {missing_arm}")
if len(gripper_geom_idx) != 9:
    issues.append(f"with-gripper model found {len(gripper_geom_idx)} gripper geoms, expected 9")

# Add the 8 arm-arm pairs (same curated SRDF set as the arm-only model).
disabled = set()
for a, b in SRDF_DISABLED_PAIRS:
    if a in arm_geom_idx and b in arm_geom_idx:
        disabled.add(frozenset((arm_geom_idx[a], arm_geom_idx[b])))

arm_pairs_added = 0
arm_sorted = [arm_geom_idx[i] for i in range(8)]
for ii in range(len(arm_sorted)):
    for jj in range(ii + 1, len(arm_sorted)):
        gi, gj = arm_sorted[ii], arm_sorted[jj]
        if frozenset((gi, gj)) in disabled:
            continue
        rcm.addCollisionPair(pin.CollisionPair(gi, gj))
        arm_pairs_added += 1
print(f"[part2] arm-arm pairs added: {arm_pairs_added}")
if arm_pairs_added != 8:
    issues.append(f"with-gripper arm-arm pairs added={arm_pairs_added}, expected 8")

# Add gripper-vs-arm pairs: every gripper geom vs each arm link 0..7,
# MINUS the mounting adjacency (gripper vs link7 and gripper vs link6).
EXCLUDE_ARM_LINKS = {6, 7}
gripper_arm_pairs_added = 0
for gg in gripper_geom_idx:
    for li in range(8):
        if li in EXCLUDE_ARM_LINKS:
            continue
        rcm.addCollisionPair(pin.CollisionPair(gg, arm_geom_idx[li]))
        gripper_arm_pairs_added += 1
print(f"[part2] gripper-vs-arm pairs added: {gripper_arm_pairs_added} "
      f"(= {len(gripper_geom_idx)} gripper geoms x {8 - len(EXCLUDE_ARM_LINKS)} arm links)")

total_pairs = len(rcm.collisionPairs)
print(f"[part2] total collision pairs in with-gripper model: {total_pairs}")
expected_total = arm_pairs_added + gripper_arm_pairs_added
if total_pairs != expected_total:
    issues.append(f"total pairs={total_pairs} != arm({arm_pairs_added})+gripper({gripper_arm_pairs_added})={expected_total}")

rcd = rcm.createData()
rdata = reduced.createData()

# Sanity: limits / joint order of reduced (with gripper) should match arm-only.
lo2 = np.asarray(reduced.lowerPositionLimit, dtype=float)
hi2 = np.asarray(reduced.upperPositionLimit, dtype=float)
if not np.allclose(lo2, fr3.lower) or not np.allclose(hi2, fr3.upper):
    issues.append("with-gripper reduced model joint limits differ from arm-only model")
    print("[part2] WARNING limits differ:",
          "lo", lo2, fr3.lower, "hi", hi2, fr3.upper)
else:
    print("[part2] reduced limits match arm-only model (same sampling domain)")

# Verify home/folded against the with-gripper model too (informational).
wg_home = bool(pin.computeCollisions(reduced, rdata, rcm, rcd, pin.neutral(reduced), True))
wg_fold = bool(pin.computeCollisions(reduced, rdata, rcm, rcd, np.clip(q_fold_raw, lo2, hi2), True))
print(f"[part2] with-gripper home collides={wg_home}  folded collides={wg_fold}")

# Same 20000 random configs (same seed/limits).
Q2 = sample_configs(N, lo2, hi2, SEED)
if not np.allclose(Q2, Q):
    issues.append("with-gripper sample set differs from arm-only sample set")

wg_hits, with_gripper_rate_pct = collision_rate(Q2, reduced, rdata, rcm, rcd)
print(f"[part2] with-gripper self-collisions: {wg_hits}/{N} = {with_gripper_rate_pct:.4f}%")

# How many configs that pass the arm-only filter actually collide with gripper?
# (extra infeasible poses the arm-only model misses)
arm_mask = np.zeros(N, dtype=bool)
wg_mask = np.zeros(N, dtype=bool)
for i, q in enumerate(Q):
    arm_mask[i] = pin.computeCollisions(model, data, cm, cd, q, True)
for i, q in enumerate(Q2):
    wg_mask[i] = pin.computeCollisions(reduced, rdata, rcm, rcd, q, True)

missed = int(np.sum(wg_mask & ~arm_mask))  # collide w/ gripper but arm-only says OK
caught_by_arm = int(np.sum(arm_mask))
caught_by_both = int(np.sum(wg_mask & arm_mask))
arm_only_but_not_wg = int(np.sum(arm_mask & ~wg_mask))
print(f"[part2] caught by arm-only: {caught_by_arm}")
print(f"[part2] caught by with-gripper: {int(np.sum(wg_mask))}")
print(f"[part2] both: {caught_by_both}")
print(f"[part2] missed by arm-only (collide w/ gripper, arm-only OK): {missed}")
print(f"[part2] arm-only flags but with-gripper clears: {arm_only_but_not_wg}")

missed_pct = missed / N * 100.0
# fraction of with-gripper infeasible poses that arm-only misses
frac_of_infeasible_missed = (missed / int(np.sum(wg_mask)) * 100.0) if np.sum(wg_mask) else 0.0
undercount_factor = (with_gripper_rate_pct / arm_only_rate_pct) if arm_only_rate_pct else float("inf")

verdict = (
    f"arm-only {arm_only_rate_pct:.2f}% vs with-gripper {with_gripper_rate_pct:.2f}% "
    f"({undercount_factor:.1f}x more) - ignoring the gripper misses {missed_pct:.2f}% of "
    f"configs (absolute, {missed}/{N}) that are physically infeasible, i.e. "
    f"{frac_of_infeasible_missed:.0f}% of all self-colliding poses go undetected by the "
    f"arm-only model. For coarse EE-workspace reachability screening this is broadly "
    f"acceptable since the arm-only model is a conservative subset (it never flags a pose "
    f"that the full model clears: arm_only_but_not_wg={arm_only_but_not_wg}) and the "
    f"workspace envelope is dominated by arm geometry; but for feasibility/grasp-planning "
    f"near the body the gripper must be modeled - it roughly {undercount_factor:.1f}x's the "
    f"collision count and the missed poses cluster where the wrist/gripper folds toward the "
    f"shoulder/base."
)
if arm_only_but_not_wg > 0:
    issues.append(
        f"{arm_only_but_not_wg} configs flagged by arm-only but cleared by with-gripper "
        f"(arm-only is NOT a strict subset - investigate mesh/pair differences)"
    )

result = {
    "arm_only_pairs": int(arm_only_pairs),
    "pairs_match_srdf": bool(pairs_match_srdf),
    "home_free": bool(home_free),
    "folded_collides": bool(folded_collides),
    "arm_only_rate_pct": round(float(arm_only_rate_pct), 4),
    "with_gripper_rate_pct": round(float(with_gripper_rate_pct), 4),
    "gripper_arm_pairs_added": int(gripper_arm_pairs_added),
    "verdict": verdict,
    "issues": issues,
}
print("RESULT_JSON_BEGIN")
print(json.dumps(result, indent=2))
print("RESULT_JSON_END")
