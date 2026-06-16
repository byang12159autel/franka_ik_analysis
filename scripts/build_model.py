#!/usr/bin/env python3
"""Migrate a minimal, self-contained FR3 arm model out of the avantbot repo.

Produces ``models/fr3_arm.urdf`` + ``models/meshes/collision/link{0..7}.stl``:
a 7-DOF FR3 arm whose kinematic tree is intact (so the ``fr3_robotiq_tcp``
frame survives) but with all ``<visual>`` and all non-arm ``<collision>``
geometry stripped, and arm collision mesh paths rewritten to local copies.

This is the ONLY step that touches the avantbot repo. After running it the
analysis project is fully standalone — it needs only pinocchio + the files
under ``models/``.

Why this shape (all verified empirically during recon):
  * The source URDF references arm meshes at
    ``package://franka_description/meshes/robot_arms/fr3/collision/linkN.stl``
    but those paths DO NOT EXIST on disk — avantbot rewrites
    ``meshes/robot_arms/fr3/`` -> ``meshes/robots/fr3v2/``. We copy from the
    real ``fr3v2`` location.
  * The gripper (Robotiq 2f85) is ignored per the analysis spec, so its
    collision geometry is dropped. The gripper *joints* remain in the tree
    (they get locked at load time), which keeps the TCP frame.
  * Visuals are dropped because the offline analysis never renders the robot
    mesh (point clouds don't need it). Add them back later by copying the
    ``.dae`` visual meshes if you want robot snapshots.

Run with plain python3 (no pinocchio needed):
    python3 scripts/build_model.py
"""
from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

# --- avantbot source locations (only needed at build time) ------------------
AVANTBOT_ASSETS = Path(
    "/home/ben/avantbot/avantbot/descriptions/_assets"
)
SRC_URDF = AVANTBOT_ASSETS / "fr3_bringup/config/fr3/fr3_robotiq.urdf"
# NOTE the fr3v2 substitution: URDF says robot_arms/fr3, real files are robots/fr3v2.
SRC_MESH_DIR = AVANTBOT_ASSETS / "franka_description/meshes/robots/fr3v2/collision"

# --- project destinations ---------------------------------------------------
PROJECT = Path(__file__).resolve().parent.parent
MODELS = PROJECT / "models"
MESH_OUT = MODELS / "meshes" / "collision"
OUT_URDF = MODELS / "fr3_arm.urdf"

ARM_LINKS = {f"fr3_link{i}" for i in range(8)}  # link0..link7 carry arm collision


def main() -> None:
    if not SRC_URDF.exists():
        raise FileNotFoundError(f"source URDF not found: {SRC_URDF}")
    if not SRC_MESH_DIR.exists():
        raise FileNotFoundError(f"source mesh dir not found: {SRC_MESH_DIR}")

    # 1. Copy the 8 arm collision STLs ------------------------------------
    MESH_OUT.mkdir(parents=True, exist_ok=True)
    copied = []
    for i in range(8):
        src = SRC_MESH_DIR / f"link{i}.stl"
        if not src.exists():
            raise FileNotFoundError(f"missing arm mesh: {src}")
        dst = MESH_OUT / f"link{i}.stl"
        shutil.copy2(src, dst)
        copied.append(dst.name)
    print(f"copied {len(copied)} arm collision meshes -> {MESH_OUT}")

    # 2. Parse + strip the URDF -------------------------------------------
    tree = ET.parse(SRC_URDF)
    root = tree.getroot()
    if root.tag != "robot":
        raise RuntimeError(
            f"unexpected URDF root tag {root.tag!r} (XML namespace?); "
            "the stripping logic assumes plain <robot> elements"
        )

    n_visual_removed = 0
    n_collision_removed = 0
    n_collision_rewritten = 0
    n_links = 0
    for link in root.findall("link"):
        n_links += 1
        name = link.get("name")

        for vis in list(link.findall("visual")):
            link.remove(vis)
            n_visual_removed += 1

        for col in list(link.findall("collision")):
            if name in ARM_LINKS:
                mesh = col.find("geometry/mesh")
                if mesh is None:
                    raise RuntimeError(
                        f"arm link {name} collision has no <mesh>; "
                        "unexpected URDF shape"
                    )
                idx = name.removeprefix("fr3_link")
                mesh.set("filename", f"package://meshes/collision/link{idx}.stl")
                n_collision_rewritten += 1
            else:
                link.remove(col)
                n_collision_removed += 1

    print(
        f"links={n_links} visuals_removed={n_visual_removed} "
        f"nonarm_collisions_removed={n_collision_removed} "
        f"arm_collisions_rewritten={n_collision_rewritten}"
    )
    if n_collision_rewritten != 8:
        raise RuntimeError(
            f"expected 8 arm collisions, rewrote {n_collision_rewritten}; "
            "arm link naming may have changed"
        )

    # 3. Write the self-contained URDF ------------------------------------
    OUT_URDF.parent.mkdir(parents=True, exist_ok=True)
    tree.write(OUT_URDF, xml_declaration=True, encoding="utf-8")
    print(f"wrote {OUT_URDF}")

    # 4. Assert no stale package:// refs remain ---------------------------
    text = OUT_URDF.read_text()
    stale = [
        tok
        for tok in ("franka_description", "robotiq_description", "fr3_bringup", "robot_arms")
        if tok in text
    ]
    if stale:
        raise RuntimeError(f"stale external mesh refs remain in URDF: {stale}")
    print("OK: URDF is self-contained (only package://meshes/... refs remain)")


if __name__ == "__main__":
    main()
