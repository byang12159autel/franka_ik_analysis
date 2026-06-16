import sys
import numpy as np
import franka_ik

np.set_printoptions(precision=6, suppress=True)

fr3 = franka_ik.load_fr3_arm(with_collision=False)
rng = np.random.default_rng(12345)

N = 50
lo, hi = fr3.lower, fr3.upper
qs = rng.uniform(lo, hi, size=(N, 7))

# sanity: in-limits
assert np.all(qs >= lo) and np.all(qs <= hi), "configs out of limits"

# ---------------------------------------------------------------
# 1. Manipulability ellipsoid axes
#    viz builds: U, s = svd(Jv); axes = U @ diag(s)
#    Verify Jv @ Jv.T == U @ diag(s^2) @ U.T
# ---------------------------------------------------------------
ellipsoid_errs = []
for q in qs:
    Jv = fr3.jacobian(q)[:3, :]            # 3x7
    U, s, Vt = np.linalg.svd(Jv)           # U:3x3, s:3, Vt:7x7  (full_matrices default True)
    # reconstruct
    recon = U @ np.diag(s**2) @ U.T
    target = Jv @ Jv.T
    err = np.max(np.abs(recon - target))
    ellipsoid_errs.append(err)
ellipsoid_axes_max_err = float(np.max(ellipsoid_errs))
print("1. ellipsoid_axes_max_err =", ellipsoid_axes_max_err)

# Also confirm the exact code path in viz: _ellipsoid_axes returns U, s from svd(J[:3,:])
from franka_ik import viz
viz_match_err = []
for q in qs:
    J = fr3.jacobian(q)
    U, sv = viz._ellipsoid_axes(J[:3, :])
    Jv = J[:3, :]
    recon = U @ np.diag(sv**2) @ U.T
    viz_match_err.append(np.max(np.abs(recon - Jv @ Jv.T)))
print("   (via viz._ellipsoid_axes) max err =", float(np.max(viz_match_err)))

# ---------------------------------------------------------------
# 2. shortest_axis_matches_min_sv
#    The shortest ellipsoid axis = U[:,argmin(s)]; check it's the left-singular
#    vector of the smallest singular value of Jv, and that moving along it
#    requires the most joint velocity.
# ---------------------------------------------------------------
shortest_ok = True
issues2 = []
for q in qs:
    Jv = fr3.jacobian(q)[:3, :]
    U, s, Vt = np.linalg.svd(Jv)
    imin = int(np.argmin(s))
    # In numpy svd, s is sorted descending, so argmin is the last index.
    # The shortest axis direction is U[:, imin].
    axis_short = U[:, imin]
    # left-singular vector of smallest sv: same column.
    # Now: "moving along it requires the most joint velocity".
    # To produce a unit Cartesian velocity v in direction axis_short, joint
    # velocity is qdot = J_pinv @ v. The required joint velocity norm = 1/sigma
    # along each left-singular direction. Smallest sigma => largest 1/sigma =>
    # most joint velocity. Verify by pseudo-inverse.
    Jpinv = np.linalg.pinv(Jv)
    # required joint velocity for unit cartesian motion along each left-sv dir
    norms = []
    for k in range(3):
        v = U[:, k]
        qdot = Jpinv @ v
        norms.append(np.linalg.norm(qdot))
    norms = np.array(norms)
    # the direction needing the MOST joint velocity should be the shortest axis
    if int(np.argmax(norms)) != imin:
        shortest_ok = False
        issues2.append(f"argmax(jointvel)={np.argmax(norms)} != argmin(s)={imin}")
    # also: required joint velocity along shortest axis ~ 1/s[imin]
    expected = 1.0 / s[imin]
    if not np.isclose(norms[imin], expected, rtol=1e-6, atol=1e-9):
        shortest_ok = False
        issues2.append(f"jointvel {norms[imin]} != 1/sigma {expected}")
    # confirm argmin(s) is indeed last index (descending order)
    if imin != len(s) - 1:
        issues2.append(f"s not descending? imin={imin}")
print("2. shortest_axis_matches_min_sv =", shortest_ok)
if issues2:
    print("   issues:", issues2[:5])

# ---------------------------------------------------------------
# 3. link_positions_match_fk
#    last point == tcp_pose(q)[0]; consecutive segments < 0.5 m
# ---------------------------------------------------------------
link_ok = True
issues3 = []
maxseg_global = 0.0
for q in qs:
    pts = fr3.link_positions(q)
    tcp = fr3.tcp_pose(q)[0]
    if not np.allclose(pts[-1], tcp, atol=1e-9):
        link_ok = False
        issues3.append(f"last point {pts[-1]} != tcp {tcp}")
    # base point should be origin
    if not np.allclose(pts[0], np.zeros(3), atol=1e-9):
        issues3.append(f"base not origin: {pts[0]}")
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    maxseg = float(segs.max())
    maxseg_global = max(maxseg_global, maxseg)
    if maxseg >= 0.5:
        link_ok = False
        issues3.append(f"segment too long: {maxseg:.4f}")
print("3. link_positions_match_fk =", link_ok, "| max segment len =", round(maxseg_global, 4))
print("   n link points =", len(fr3.link_positions(qs[0])), "(njoints =", fr3.model.njoints, ")")
if issues3:
    print("   issues:", issues3[:5])

# Print example segment lengths for one config
pts0 = fr3.link_positions(qs[0])
segs0 = np.linalg.norm(np.diff(pts0, axis=0), axis=1)
print("   example segment lengths:", np.round(segs0, 4))

# ---------------------------------------------------------------
# 4. figures
# ---------------------------------------------------------------
from pathlib import Path
figdir = Path("/home/ben/franka_ik_analysis/out/figures")
pngs = sorted(figdir.glob("*.png"))
n_figures = len(pngs)
sizes = {p.name: p.stat().st_size for p in pngs}
figures_nonempty = all(s > 5 * 1024 for s in sizes.values()) and n_figures == 8
print("4. n_figures =", n_figures, "figures_nonempty =", figures_nonempty)
for name, sz in sizes.items():
    print(f"   {name}: {sz/1024:.1f} KB")

print("\nSUMMARY")
print("ellipsoid_axes_max_err:", ellipsoid_axes_max_err)
print("shortest_axis_matches_min_sv:", shortest_ok)
print("link_positions_match_fk:", link_ok)
print("figures_nonempty:", figures_nonempty, "n_figures:", n_figures)
