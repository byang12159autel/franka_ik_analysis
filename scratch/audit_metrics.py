"""Adversarial audit of franka_ik metric math (metrics.py / sampler.py)."""
import numpy as np
import pinocchio as pin
from franka_ik import load_fr3_arm, singularity_metrics

np.set_printoptions(precision=6, suppress=True)

fr3 = load_fr3_arm()
model, data = fr3.model, fr3.data
lwa = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
local = pin.ReferenceFrame.LOCAL
world = pin.ReferenceFrame.WORLD
tcp = fr3.tcp_frame_id
lo, hi = fr3.lower, fr3.upper

def jac_at(q, fid, ref=lwa):
    pin.computeJointJacobians(model, data, q)
    pin.updateFramePlacements(model, data)
    return pin.getFrameJacobian(model, data, fid, ref).copy()

# ----------------------------------------------------------------------
# CHECK 1: manipulability identity prod(sv) == sqrt(det(J J^T))
# ----------------------------------------------------------------------
rng = np.random.default_rng(12345)
N = 2000
max_relerr = 0.0
n_neg_det = 0
n_tiny_det = 0
worst = None
for _ in range(N):
    q = rng.uniform(lo, hi)
    J = jac_at(q, tcp, lwa)
    sv = np.linalg.svd(J, compute_uv=False)
    prod_sv = np.prod(sv)
    JJt = J @ J.T
    detJJt = np.linalg.det(JJt)
    if detJJt < 0:
        n_neg_det += 1
    if abs(detJJt) < 1e-30:
        n_tiny_det += 1
    sqrt_det = np.sqrt(max(detJJt, 0.0))
    denom = max(abs(prod_sv), 1e-300)
    relerr = abs(prod_sv - sqrt_det) / denom
    if relerr > max_relerr:
        max_relerr = relerr
        worst = (prod_sv, sqrt_det, detJJt)
print("CHECK 1 manip identity:")
print(f"  N={N}  max_relerr={max_relerr:.3e}")
print(f"  neg_det={n_neg_det}  tiny_det(<1e-30)={n_tiny_det}")
print(f"  worst (prod_sv, sqrt_det, detJJt) = {worst}")

# Also sanity: does singularity_metrics manipulability match prod(sv)?
J = jac_at(rng.uniform(lo, hi), tcp)
m = singularity_metrics(J)
sv = np.linalg.svd(J, compute_uv=False)
print(f"  metrics.manipulability vs prod(sv): {m['manipulability']:.6e} vs {np.prod(sv):.6e}")

# ----------------------------------------------------------------------
# CHECK 2: linear/angular block correctness
# ----------------------------------------------------------------------
print("\nCHECK 2 linear/angular blocks:")
ok_lin = True
ok_ang = True
for _ in range(500):
    q = rng.uniform(lo, hi)
    J = jac_at(q, tcp)
    m = singularity_metrics(J)
    lin_true = np.linalg.svd(J[:3, :], compute_uv=False)[-1]
    ang_true = np.linalg.svd(J[3:, :], compute_uv=False)[-1]
    if not np.isclose(m["sigma_min_linear"], lin_true, rtol=1e-12, atol=0):
        ok_lin = False
    if not np.isclose(m["sigma_min_angular"], ang_true, rtol=1e-12, atol=0):
        ok_ang = False
print(f"  sigma_min_linear matches svd(J[:3])[-1]: {ok_lin}")
print(f"  sigma_min_angular matches svd(J[3:])[-1]: {ok_ang}")

# Row convention test: pure base-frame translation should be a LINEAR (top 3 rows) effect.
# Use the LWA Jacobian. Verify J[:3] is the d(position_world)/dq block by comparing
# to finite-difference of data.oMf[tcp].translation.
q0 = pin.neutral(model)
J = jac_at(q0, tcp)
eps = 1e-6
fd_lin = np.zeros((3, model.nv))
fd_ang = np.zeros((3, model.nv))
def fk_frame(q):
    pin.framesForwardKinematics(model, data, q)
    return data.oMf[tcp].copy()
M0 = fk_frame(q0)
for j in range(model.nv):
    dq = np.zeros(model.nv); dq[j] = eps
    qp = pin.integrate(model, q0, dq)
    Mp = fk_frame(qp)
    # world-frame linear velocity of frame origin
    fd_lin[:, j] = (Mp.translation - M0.translation) / eps
    # world-frame angular: log of relative rotation expressed in world
    dR = Mp.rotation @ M0.rotation.T
    fd_ang[:, j] = pin.log3(dR) / eps
lin_err = np.max(np.abs(fd_lin - J[:3, :]))
ang_err = np.max(np.abs(fd_ang - J[3:, :]))
print(f"  FD check: max|fd_lin - J[:3]| = {lin_err:.3e}  (LWA top rows == d(world pos)/dq)")
print(f"  FD check: max|fd_ang - J[3:]| = {ang_err:.3e}  (LWA bottom rows == world angular)")

# "pure base-frame translation -> linear block dominates": a config where moving
# joint causes mostly translation. Check that the top-3 rows carry the world
# translational velocity (norm) and that's what 'linear' captures.
col_lin_norm = np.linalg.norm(J[:3, :], axis=0)
col_ang_norm = np.linalg.norm(J[3:, :], axis=0)
print(f"  per-joint |linear-col| = {col_lin_norm}")
print(f"  per-joint |angular-col| = {col_ang_norm} (rad, O(1) expected)")

# ----------------------------------------------------------------------
# CHECK 3: LWA vs LOCAL vs WORLD for translational manipulability
# ----------------------------------------------------------------------
print("\nCHECK 3 LWA assessment (numbers):")
q = rng.uniform(lo, hi)
J_lwa = jac_at(q, tcp, lwa)
J_loc = jac_at(q, tcp, local)
J_wld = jac_at(q, tcp, world)
# singular values of full are rotation-invariant between LWA and LOCAL (orthogonal transform)
sv_lwa = np.linalg.svd(J_lwa, compute_uv=False)
sv_loc = np.linalg.svd(J_loc, compute_uv=False)
sv_wld = np.linalg.svd(J_wld, compute_uv=False)
print(f"  full sv LWA : {sv_lwa}")
print(f"  full sv LOCAL: {sv_loc}")
print(f"  full sv WORLD: {sv_wld}")
# linear-block smallest sv across refs
lin_lwa = np.linalg.svd(J_lwa[:3], compute_uv=False)
lin_loc = np.linalg.svd(J_loc[:3], compute_uv=False)
lin_wld = np.linalg.svd(J_wld[:3], compute_uv=False)
print(f"  lin-block sv LWA : {lin_lwa}")
print(f"  lin-block sv LOCAL: {lin_loc}")
print(f"  lin-block sv WORLD: {lin_wld}")
# Does LWA linear block == WORLD linear block? (both express in world axes)
print(f"  LWA lin == WORLD lin block max|diff|: {np.max(np.abs(J_lwa[:3]-J_wld[:3])):.3e}")
print(f"  LWA tcp world pos: {data.oMf[tcp].translation}")

# ----------------------------------------------------------------------
# CHECK 4: near-singular behaves
# ----------------------------------------------------------------------
print("\nCHECK 4 near-singular:")
# Well-conditioned reference: search a few random configs for a good one.
best = None
for _ in range(300):
    q = rng.uniform(lo, hi)
    J = jac_at(q, tcp)
    mm = singularity_metrics(J)
    if best is None or mm["sigma_min_linear"] > best[1]["sigma_min_linear"]:
        best = (q, mm)
q_good, m_good = best
print(f"  well-conditioned: smin_full={m_good['sigma_min_full']:.4e} "
      f"smin_lin={m_good['sigma_min_linear']:.4e} cond={m_good['condition_full']:.2f}")

# Near-singular: FR3 wrist singularity when joint5 ~ 0 (aligns wrist axes), and
# arm-extended elbow singularity. joint4 range is [-3.077,-0.117]; closest-to-0
# (straightest) is joint4 = upper = -0.117. Build an extended-arm config:
# joints near zero where allowed, joint4 at its straightest (near 0).
q_sing = np.array([0.0, 0.0, 0.0, hi[3] - 1e-3, 0.0, hi[5]/2, 0.0])
# clamp into limits
q_sing = np.clip(q_sing, lo, hi)
J = jac_at(q_sing, tcp)
m_sing = singularity_metrics(J)
print(f"  extended (j4~straight): q={np.round(q_sing,3)}")
print(f"    smin_full={m_sing['sigma_min_full']:.4e} smin_lin={m_sing['sigma_min_linear']:.4e} "
      f"cond={m_sing['condition_full']:.2f}")

# Wrist singularity: joint5 -> 0, joint6 -> 0 region. joint6 range [0.44,4.622].
q_wrist = np.array([0.0, -0.3, 0.0, -1.5, 0.0, 0.44 + 1e-3, 0.0])
q_wrist = np.clip(q_wrist, lo, hi)
J = jac_at(q_wrist, tcp)
m_wrist = singularity_metrics(J)
print(f"  wrist (j5=0, j6 at lower limit): smin_full={m_wrist['sigma_min_full']:.4e} "
      f"smin_lin={m_wrist['sigma_min_linear']:.4e} cond={m_wrist['condition_full']:.2f}")

# Also do a small scan toward straightening the arm to show smin_full dropping.
print("  scan joint4 from mid toward straightest (hi):")
for frac in [0.0, 0.5, 0.9, 0.99, 1.0]:
    j4 = lo[3] + frac * (hi[3] - lo[3])
    qq = np.array([0.0, 0.0, 0.0, j4, 0.0, hi[5]/2, 0.0])
    qq = np.clip(qq, lo, hi)
    mm = singularity_metrics(jac_at(qq, tcp))
    print(f"    j4={j4:+.3f} (frac {frac:.2f})  smin_full={mm['sigma_min_full']:.4e} "
          f"smin_lin={mm['sigma_min_linear']:.4e} cond={mm['condition_full']:.1f}")

near_sing = (m_sing["sigma_min_full"] < 0.5 * m_good["sigma_min_full"] or
             m_wrist["sigma_min_full"] < 0.5 * m_good["sigma_min_full"] or
             m_sing["condition_full"] > 5 * m_good["condition_full"] or
             m_wrist["condition_full"] > 5 * m_good["condition_full"])
print(f"  near_singular_behaves={near_sing}")

# ----------------------------------------------------------------------
# CHECK 5: home TCP position at neutral
# ----------------------------------------------------------------------
print("\nCHECK 5 home TCP:")
q0 = pin.neutral(model)
pin.framesForwardKinematics(model, data, q0)
home_tcp = data.oMf[tcp].translation.copy()
home_flange = data.oMf[fr3.flange_frame_id].translation.copy()
print(f"  neutral q = {np.round(q0,4)}")
print(f"  TCP world pos = {home_tcp}")
print(f"  flange world pos = {home_flange}")
print(f"  reach radius from base = {np.linalg.norm(home_tcp):.4f}")
plausible = (0.3 <= home_tcp[2] <= 1.2 and abs(home_tcp[0]) < 0.85
             and abs(home_tcp[1]) < 0.85 and np.linalg.norm(home_tcp) < 1.2)
print(f"  home_tcp_plausible={plausible}")
