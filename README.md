# franka_ik_analysis

Offline workspace and manipulability analysis for the **FR3 (Franka Research 3)** arm.

## Overview

Before trusting an inverse-kinematics system, it helps to know the robot's
kinematics cold: where the arm is dexterous, where it's near-singular, where a
required gripper orientation is hard to achieve, and how much posture redundancy
a given location offers. This project answers those questions **offline** by
sampling the FR3 model directly and analyzing the Jacobian — no live IK loop
required.

Crucially, it samples the **exact same model the production IK uses**: the same
URDF, frames, joint ordering, and limits that the avantbot Pink solver loads (the
underlying kinematics are Pinocchio's). So conclusions drawn here transfer
directly to the real IK system.

It answers two complementary questions:

1. **Which robot postures are intrinsically good or bad?** — per-configuration
   manipulability, singular values, joint-limit margin, self-collision.
2. **At this XYZ location, with this gripper orientation, how good is IK?** —
   reachability, posture redundancy, and quality conditioned on a fixed
   orientation, using the real Pink differential-IK solver.

This is far more informative than a binary reachable/unreachable workspace
sphere.

## Getting Started

### Prerequisites

- The **avantbot** repo at `~/avantbot` with its pixi environment
  (`humble-kinematics`), which provides Pinocchio 2.7 + hppfcl + Pink. The
  `run.sh` wrapper uses this interpreter; all analysis code and data live in
  this project. (To drop the avantbot dependency, see [Roadmap](#roadmap).)

### Build the model (one-time)

Generate the self-contained FR3 arm model. Pure stdlib — no environment needed:

```bash
python3 scripts/build_model.py
```

This produces `models/fr3_arm.urdf` and the 8 arm collision meshes. You only need
to re-run it if `models/` is missing or you want to regenerate from avantbot.

## Usage

Everything runs through `./run.sh <script> [args]`. Run the three pipelines in
order — each builds on the previous one's output:

```bash
# 1. Forward configuration-space sampling -> out/samples_200k.npz  (~5 s)
./run.sh scripts/run_sampling.py --n 200000 --resolution 0.04 --out out/samples_200k.npz

# 2. Orientation-conditioned reachability/quality -> out/orientation.npz  (~65 s)
./run.sh scripts/run_orientation.py --n-positions 400 --n-seeds 12 --out out/orientation.npz

# 3. Render all figures -> out/figures/*.png  (~10 s)
./run.sh scripts/make_plots.py
```

If you only want to see results, the latest outputs are already in `out/` — open
`out/figures/*.png`.

### Flags

| Script | Flag | Meaning |
| --- | --- | --- |
| `run_sampling.py` | `--n` | number of random configurations |
| | `--resolution` | voxel edge length in metres |
| | `--frame {tcp,flange}` | which frame to sample (`tcp` = grasp point) |
| | `--seed`, `--no-collision` | RNG seed; skip self-collision filtering |
| `run_orientation.py` | `--n-positions` | target positions (drawn from the forward cloud) |
| | `--n-seeds` | IK seeds per target (16–20 for safety-critical poses) |
| | `--samples` | forward `.npz` to draw positions from |
| `make_plots.py` | `--samples`, `--orientation` | input `.npz` files |
| | `--outdir`, `--n-rep` | figure dir; # representative configs |

## The model

`franka_ik.load_fr3_arm()` builds the model the way Pink does, then **locks the 6
movable Robotiq gripper joints**, leaving a clean **7-DOF arm**:

- `nq == nv == 7`, joints `fr3_joint1..7` in order, all limits finite.
  (The raw model's `nq` is 17 — the Robotiq _continuous_ joints use a cos/sin
  parametrization with infinite limits that would break uniform sampling.
  Locking removes them.)
- Sampling frame: **`fr3_robotiq_tcp`** (the grasp point; survives gripper
  locking as a fixed offset). The flange `fr3_link8` is also available.

The migrated model is verified **bit-identical** in forward kinematics to the
original avantbot model (0.0 m / 0.0 rad error over thousands of configs).

### Self-collision is arm-only

Self-collision uses the **8 SRDF-derived arm-link pairs only**; the gripper is
ignored. This is a _strict conservative subset_ — it never flags a pose the full
model would clear. On random configs the rate is 2.87% (arm-only) vs 3.84%
(with-gripper), so it misses ~25% of self-collisions, all in the
wrist-folded-toward-body region. **Fine for workspace/envelope screening;
reconsider for grasp planning near the robot body.**

## Outputs

`run_sampling.py` writes per-sample parallel arrays (`q`, `position`,
`in_collision`, `joint_limit_margin`, and the σ-metrics, which are `NaN` for
colliding samples) plus a voxel map (`voxel_center`, `voxel_count`,
`voxel_best/median/worst`).

### Metrics

From the `LOCAL_WORLD_ALIGNED` frame Jacobian `J` (rows 0:3 linear / 3:6 angular):

| Metric | Meaning |
| --- | --- |
| `sigma_min_linear` | **Headline metric.** Smallest singular value of the translational block — worst-case Cartesian translation weakness, in clean (metre) units. |
| `sigma_min_angular` | Rotational counterpart. |
| `sigma_min_full`, `condition_full` | Full 6D conditioning. |
| `manipulability` | Yoshikawa `sqrt(det(J Jᵀ))` = ∏ singular values. The 6D value mixes m·rad units — treat as a _relative within-model_ signal only. |
| `joint_limit_margin` | Smallest normalized distance to any joint limit (0 = at a limit, 0.5 = centered). |

Classify quality using **empirical percentiles of your own distribution**
(`franka_ik.voxels.classify_thresholds`), not universal magic numbers — the right
cutoff depends on Jacobian frame, tool offset, and units.

## Orientation-conditioned analysis

Pure joint-space sampling smears all orientations together, so a location can
look excellent even if your _required_ gripper orientation is hard there.
`run_orientation.py` targets positions with each fixed gripper-orientation class
(`down`, `forward`, `up`, `side_left` — defined by the TCP +z approach axis) and
runs **Pink's real differential-IK QP from multiple random seeds** per target.

Per-seed convergence to a specific 6-DOF pose is only ~30% (orientation local
minima — exactly why multiple seeds matter), so 12 seeds are used (~98% chance of
finding a reachable pose; verified 100% detection / 100% rejection in testing).
Per class it reports reachability, posture redundancy (distinct converged
solutions), and quality at the collision-free solutions.

Example (400 positions): `up` 70% reachable, `forward` 58%, `side_left` 56%,
`down` 44% — top-down grasps are hardest, with ~6 distinct postures per reachable
pose.

## Visualization

`make_plots.py` renders headless (matplotlib Agg — no display needed; the arm is
drawn as a stick figure since the model is collision-only):

- EE cloud colored by `sigma_min_linear` and by `joint_limit_margin`
- Voxel sample-count (redundancy) map
- σ_min histograms (full / linear / angular) with p5/p50/p80 lines
- Top-N and bottom-N representative configs as stick figures with the
  **translational manipulability ellipsoid** (shortest axis = hardest Cartesian
  direction)
- Per-orientation-class workspace maps (reachable points colored by best σ,
  unreachable as grey ×)

## Project layout

```
models/      generated self-contained URDF + arm collision meshes
franka_ik/   model.py · metrics.py · sampler.py · voxels.py
             orientation.py (multi-seed Pink IK) · viz.py
scripts/     build_model.py (migration) · run_sampling.py
             run_orientation.py · make_plots.py
run.sh       wrapper that runs scripts via avantbot's pinocchio env
scratch/     recon / tuning / verification probes (reference)
out/         samples_200k.npz · orientation.npz · figures/*.png
```

## Roadmap

- **Gripper-aware collision** — rebuild keeping gripper collisions to catch the
  wrist-fold-toward-body poses the arm-only filter misses.
- **Standalone environment** — add a `pixi.toml` here (pinocchio from
  conda-forge) to drop the avantbot dependency.
- **Denser orientation analysis** — more positions/seeds, or a regular voxel grid
  instead of subsampling the forward cloud.
