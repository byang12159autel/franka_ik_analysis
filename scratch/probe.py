#!/usr/bin/env python3
"""Empirical ground-truth probe for FR3 -> pinocchio migration.

Proves end-to-end:
  1. buildModelFromUrdf (full model, nq > 7 due to gripper)
  2. buildGeomFromUrdf COLLISION with working mesh resolution
  3. reduce to 7-DOF arm via buildReducedModel (geometry-aware overload)
  4. TCP frame + flange frame existence
  5. self-collision: free on home, collides on folded
  6. Jacobian 6x7 + singular values
"""
import os
import sys
import tempfile

import numpy as np
import pinocchio as pin

ASSETS = "/home/ben/avantbot/avantbot/descriptions/_assets"
URDF = os.path.join(ASSETS, "fr3_bringup/config/fr3/fr3_robotiq.urdf")

FRANKA_DIR = os.path.join(ASSETS, "franka_description")
ROBOTIQ_DIR = os.path.join(ASSETS, "robotiq_description")
FR3_BRINGUP_DIR = os.path.join(ASSETS, "fr3_bringup")

print("=" * 70)
print("pinocchio", pin.__version__)
try:
    import hppfcl
    print("hppfcl", getattr(hppfcl, "__version__", "present"))
    HPPFCL = True
except Exception as e:  # noqa
    print("hppfcl NOT available:", e)
    HPPFCL = False
print("WITH_HPP_FCL_BINDINGS:", pin.WITH_HPP_FCL_BINDINGS if hasattr(pin, "WITH_HPP_FCL_BINDINGS") else "?")
print("=" * 70)

# ---------------------------------------------------------------------------
# MESH RESOLUTION RECIPE
# The URDF references package://franka_description/meshes/robot_arms/fr3/...
# but on disk the files live under .../meshes/robots/fr3v2/...
# Recipe: read URDF text, string-replace 'meshes/robot_arms/fr3/' ->
# 'meshes/robots/fr3v2/', write to a temp .urdf, then load with
# package_dirs=[ASSETS] so that 'package://NAME/path' resolves to
# ASSETS/NAME/path (pinocchio appends the package name to each package_dir).
# ---------------------------------------------------------------------------
with open(URDF, "r") as f:
    urdf_text = f.read()

n_before = urdf_text.count("meshes/robot_arms/fr3/")
urdf_fixed = urdf_text.replace("meshes/robot_arms/fr3/", "meshes/robots/fr3v2/")
n_after = urdf_fixed.count("meshes/robot_arms/fr3/")
print(f"Mesh path substitutions applied: {n_before} (remaining stale: {n_after})")

tmpdir = tempfile.mkdtemp(prefix="fr3_probe_")
URDF_FIXED = os.path.join(tmpdir, "fr3_robotiq_fixed.urdf")
with open(URDF_FIXED, "w") as f:
    f.write(urdf_fixed)
print("Rewritten URDF:", URDF_FIXED)

PKG_DIRS = [ASSETS]

# ---------------------------------------------------------------------------
# 1. Full model
# ---------------------------------------------------------------------------
print("\n--- 1. FULL MODEL ---")
model = pin.buildModelFromUrdf(URDF_FIXED)
print("full nq =", model.nq, " nv =", model.nv, " njoints =", model.njoints)
movable = []
for jid in range(1, model.njoints):
    jname = model.names[jid]
    jm = model.joints[jid]
    print(f"  joint[{jid}] {jname:42s} {jm.shortname():14s} nq={jm.nq} nv={jm.nv}")
    movable.append(jname)

# ---------------------------------------------------------------------------
# 2. Collision geometry
# ---------------------------------------------------------------------------
print("\n--- 2. COLLISION GEOMETRY ---")
collision_model = pin.buildGeomFromUrdf(
    model, URDF_FIXED, pin.GeometryType.COLLISION, package_dirs=PKG_DIRS
)
visual_model = pin.buildGeomFromUrdf(
    model, URDF_FIXED, pin.GeometryType.VISUAL, package_dirs=PKG_DIRS
)
print("collision geom objects:", len(collision_model.geometryObjects))
for go in collision_model.geometryObjects:
    has_mesh = go.geometry is not None
    print(f"  geom {go.name:40s} mesh_loaded={has_mesh} path={os.path.basename(go.meshPath) if go.meshPath else '(prim)'}")

# ---------------------------------------------------------------------------
# 3. Reduce to 7-DOF
# ---------------------------------------------------------------------------
print("\n--- 3. REDUCED MODEL (lock gripper) ---")
joints_to_lock = [
    "robotiq_85_left_knuckle_joint",
    "robotiq_85_right_knuckle_joint",
    "robotiq_85_left_inner_knuckle_joint",
    "robotiq_85_right_inner_knuckle_joint",
    "robotiq_85_left_finger_tip_joint",
    "robotiq_85_right_finger_tip_joint",
]
lock_ids = []
for n in joints_to_lock:
    if model.existJointName(n):
        lock_ids.append(model.getJointId(n))
    else:
        print("  WARN: lock joint not found:", n)
print("lock joint ids:", lock_ids)

q_ref = pin.neutral(model)
reduced_model, (reduced_collision, reduced_visual) = pin.buildReducedModel(
    model, [collision_model, visual_model], lock_ids, q_ref
)
print("reduced nq =", reduced_model.nq, " nv =", reduced_model.nv, " njoints =", reduced_model.njoints)
for jid in range(1, reduced_model.njoints):
    print(f"  reduced joint[{jid}] {reduced_model.names[jid]:20s} {reduced_model.joints[jid].shortname()}")

lo = np.asarray(reduced_model.lowerPositionLimit)
hi = np.asarray(reduced_model.upperPositionLimit)
print("lowerPositionLimit:", lo)
print("upperPositionLimit:", hi)
finite = bool(np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)))
print("ALL LIMITS FINITE:", finite)

# verify random sampling works
try:
    qr = pin.randomConfiguration(reduced_model)
    print("randomConfiguration sample OK, shape:", qr.shape)
    sampling_ok = True
except Exception as e:  # noqa
    print("randomConfiguration FAILED:", e)
    sampling_ok = False

# ---------------------------------------------------------------------------
# 4. Frames
# ---------------------------------------------------------------------------
print("\n--- 4. FRAMES ---")
print("reduced nframes =", reduced_model.nframes)
tcp_name = "fr3_robotiq_tcp"
tcp_exists = reduced_model.existFrame(tcp_name)
print(f"TCP frame '{tcp_name}' exists:", tcp_exists)
tcp_id = reduced_model.getFrameId(tcp_name) if tcp_exists else -1
print("TCP frame id:", tcp_id, "(< nframes:", tcp_id < reduced_model.nframes if tcp_exists else "n/a", ")")

# flange frame candidates
flange_name = None
for cand in ["fr3_link8", "fr3_hand", "fr3_link7"]:
    if reduced_model.existFrame(cand):
        flange_name = cand
        print(f"flange candidate present: {cand}")
        if cand != "fr3_link7":
            break
print("All frames (first 60):")
for i, fr in enumerate(reduced_model.frames):
    if i >= 60:
        print("  ... (%d total)" % reduced_model.nframes)
        break
    print(f"  frame[{i}] {fr.name:32s} type={fr.type}")

# ---------------------------------------------------------------------------
# 5. Self-collision
# ---------------------------------------------------------------------------
print("\n--- 5. SELF-COLLISION ---")
# map link name -> geom index in reduced_collision for arm links
def arm_geom_index(linkidx):
    """Find geometry object whose name corresponds to fr3_link{linkidx}."""
    target = f"fr3_link{linkidx}"
    for gi, go in enumerate(reduced_collision.geometryObjects):
        # geom names are typically '<link>_0' style
        if go.name.startswith(target) and (
            go.name == target or go.name[len(target):].startswith("_")
        ):
            return gi
    return None

arm_geoms = {i: arm_geom_index(i) for i in range(8)}
print("arm link -> geom idx:", arm_geoms)

# SRDF-derived disable list (arm link indices)
srdf_disabled = [
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7),  # adjacent
    (0, 2), (0, 3), (0, 4), (1, 3), (1, 4), (2, 4), (2, 6),
    (3, 5), (3, 6), (3, 7), (4, 6), (4, 7), (5, 7),           # never/default
]
# Build set of disabled geom-index pairs
disabled_geom_pairs = set()
for (a, b) in srdf_disabled:
    ga, gb = arm_geoms.get(a), arm_geoms.get(b)
    if ga is not None and gb is not None:
        disabled_geom_pairs.add(frozenset((ga, gb)))

# Identify gripper / non-arm geoms so we can drop any pair touching them
arm_geom_idx_set = {g for g in arm_geoms.values() if g is not None}
all_geom_idx = set(range(len(reduced_collision.geometryObjects)))
nonarm_geom_idx = all_geom_idx - arm_geom_idx_set

# Add only the ARM-ARM pairs that are NOT SRDF-disabled. We avoid
# addAllCollisionPairs() because StdVec_CollisionPair has no clear(); instead
# we explicitly add the curated set via pin.CollisionPair(i, j).
sorted_arm = sorted(arm_geom_idx_set)
for ii in range(len(sorted_arm)):
    for jj in range(ii + 1, len(sorted_arm)):
        gi, gj = sorted_arm[ii], sorted_arm[jj]
        if frozenset((gi, gj)) in disabled_geom_pairs:
            continue
        reduced_collision.addCollisionPair(pin.CollisionPair(gi, gj))
num_pairs = len(reduced_collision.collisionPairs)
print("active ARM self-collision pairs after filtering:", num_pairs)
for cp in reduced_collision.collisionPairs:
    ni = reduced_collision.geometryObjects[cp.first].name
    nj = reduced_collision.geometryObjects[cp.second].name
    print(f"   pair: {ni} <-> {nj}")

# data
data = reduced_model.createData()
geom_data = reduced_collision.createData()

def collides(q):
    pin.computeCollisions(reduced_model, data, reduced_collision, geom_data, q, False)
    res = False
    for k in range(len(reduced_collision.collisionPairs)):
        cr = geom_data.collisionResults[k]
        if cr.isCollision():
            res = True
    return res

def collisions_detail(q):
    pin.computeCollisions(reduced_model, data, reduced_collision, geom_data, q, False)
    out = []
    for k in range(len(reduced_collision.collisionPairs)):
        cr = geom_data.collisionResults[k]
        if cr.isCollision():
            cp = reduced_collision.collisionPairs[k]
            out.append((reduced_collision.geometryObjects[cp.first].name,
                        reduced_collision.geometryObjects[cp.second].name))
    return out

q_home = pin.neutral(reduced_model)
home_collides = collides(q_home)
print("HOME config collides:", home_collides, "(expect False)")
if home_collides:
    print("  home collisions:", collisions_detail(q_home))

# Folded config: drive joints to fold arm onto itself. Try several.
self_collision_works = False
folded_used = None
folded_detail = None
# joint order in reduced model: index in q == fr3_joint1..7 (revolute)
candidates = []
# Strong fold: j2 forward, j4 back, j6 forward
candidates.append(np.array([0.0, 1.6, 0.0, -2.9, 0.0, 3.5, 0.0]))
candidates.append(np.array([0.0, 1.7, 0.0, -3.0, 0.0, 0.0, 0.0]))
candidates.append(np.array([0.0, -1.7, 0.0, -0.1, 0.0, 3.7, 0.0]))
candidates.append(np.array([0.0, 1.0, 3.0, -3.0, 3.0, 3.7, 0.0]))
candidates.append(np.array([0.0, 1.76, 0.0, -3.07, 0.0, 3.75, 0.0]))
# clip to limits
for ci, qc in enumerate(candidates):
    qcc = np.clip(qc, lo, hi)
    c = collides(qcc)
    det = collisions_detail(qcc)
    print(f"FOLDED cand {ci} q={np.round(qcc,2)} collides={c} pairs={det}")
    if c and not home_collides:
        self_collision_works = True
        folded_used = qcc
        folded_detail = det
        break

print("SELF-COLLISION DETECTION WORKS:", self_collision_works)

# ---------------------------------------------------------------------------
# 6. Jacobian
# ---------------------------------------------------------------------------
print("\n--- 6. JACOBIAN ---")
jac_shape = None
svals = None
if tcp_exists:
    q = pin.neutral(reduced_model)
    q = np.clip(np.array([0.0, -0.3, 0.0, -1.8, 0.0, 1.5, 0.7]), lo, hi)
    pin.computeJointJacobians(reduced_model, data, q)
    pin.framesForwardKinematics(reduced_model, data, q)
    pin.updateFramePlacements(reduced_model, data)
    J = pin.getFrameJacobian(reduced_model, data, tcp_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    jac_shape = J.shape
    svals = np.linalg.svd(J, compute_uv=False)
    print("Jacobian shape:", jac_shape, "(expect (6,7))")
    print("singular values:", np.round(svals, 5))
    print("TCP placement translation:", np.round(data.oMf[tcp_id].translation, 4))
else:
    print("TCP frame missing; cannot compute frame Jacobian")

# ---------------------------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("SUMMARY")
print("  full nq:", model.nq)
print("  reduced nq:", reduced_model.nq, " njoints:", reduced_model.njoints)
print("  limits finite:", finite, " sampling_ok:", sampling_ok)
print("  tcp_exists:", tcp_exists, " flange:", flange_name)
print("  collision geom objs:", len(reduced_collision.geometryObjects))
print("  arm self-collision pairs:", num_pairs)
print("  self-collision works:", self_collision_works)
print("  jacobian shape:", jac_shape)
print("=" * 70)
