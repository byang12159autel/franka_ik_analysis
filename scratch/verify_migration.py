#!/usr/bin/env python3
"""Verify the MIGRATED standalone FR3 arm is kinematically IDENTICAL to the
ORIGINAL avantbot model.

Run:
  cd /home/ben/avantbot && PYTHONPATH=/home/ben/franka_ik_analysis \
    pixi run -e humble-kinematics python /home/ben/franka_ik_analysis/scripts/verify_migration.py
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pinocchio as pin

from franka_ik import load_fr3_arm

SRC_URDF = Path(
    "/home/ben/avantbot/avantbot/descriptions/_assets/"
    "fr3_bringup/config/fr3/fr3_robotiq.urdf"
)
GRIPPER_JOINTS_TO_LOCK = [
    "robotiq_85_left_knuckle_joint",
    "robotiq_85_right_knuckle_joint",
    "robotiq_85_left_inner_knuckle_joint",
    "robotiq_85_right_inner_knuckle_joint",
    "robotiq_85_left_finger_tip_joint",
    "robotiq_85_right_finger_tip_joint",
]
TCP_FRAME = "fr3_robotiq_tcp"
FLANGE_FRAME = "fr3_link8"
N = 3000
ATOL_LIM = 1e-9


def build_original():
    text = SRC_URDF.read_text()
    text = text.replace("meshes/robot_arms/fr3/", "meshes/robots/fr3v2/")
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".urdf", delete=False
    ) as tmp:
        tmp.write(text)
        tmp_path = tmp.name

    full = pin.buildModelFromUrdf(tmp_path)
    lock_ids = [
        full.getJointId(n) for n in GRIPPER_JOINTS_TO_LOCK if full.existJointName(n)
    ]
    reduced = pin.buildReducedModel(full, lock_ids, pin.neutral(full))
    return reduced


def frame_id(model, name):
    if not model.existFrame(name):
        raise RuntimeError(f"frame {name!r} missing")
    return model.getFrameId(name)


def fk_placement(model, data, q, fid):
    pin.framesForwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    return model.frames  # placeholder; we read oMf below from data


def main():
    issues = []

    # ----- A) MIGRATED -----
    fr3 = load_fr3_arm()
    modelA = fr3.model
    tcpA = fr3.tcp_frame_id
    flangeA = frame_id(modelA, FLANGE_FRAME)
    dataA = modelA.createData()

    # ----- B) ORIGINAL -----
    modelB = build_original()
    tcpB = frame_id(modelB, TCP_FRAME)
    flangeB = frame_id(modelB, FLANGE_FRAME)
    dataB = modelB.createData()

    # ----- Check 1: joint order -----
    namesA = list(modelA.names[1:])
    namesB = list(modelB.names[1:])
    joint_order_match = namesA == namesB
    expected = [f"fr3_joint{i}" for i in range(1, 8)]
    if not joint_order_match:
        issues.append(f"joint order differs: A={namesA} B={namesB}")
    if namesA != expected:
        issues.append(f"modelA joint names != fr3_joint1..7: {namesA}")
    if namesB != expected:
        issues.append(f"modelB joint names != fr3_joint1..7: {namesB}")

    if modelA.nq != 7:
        issues.append(f"modelA.nq={modelA.nq} (expected 7)")
    if modelB.nq != 7:
        issues.append(f"modelB.nq={modelB.nq} (expected 7)")

    # ----- Check 2: limits -----
    loA = np.asarray(modelA.lowerPositionLimit, dtype=float)
    hiA = np.asarray(modelA.upperPositionLimit, dtype=float)
    loB = np.asarray(modelB.lowerPositionLimit, dtype=float)
    hiB = np.asarray(modelB.upperPositionLimit, dtype=float)
    limits_match = bool(
        np.allclose(loA, loB, atol=ATOL_LIM)
        and np.allclose(hiA, hiB, atol=ATOL_LIM)
    )
    if not limits_match:
        issues.append(
            f"limits differ: |dlo|max={np.max(np.abs(loA-loB)):.3e} "
            f"|dhi|max={np.max(np.abs(hiA-hiB)):.3e}"
        )
    if not (np.all(np.isfinite(loA)) and np.all(np.isfinite(hiA))):
        issues.append("modelA has non-finite limits")
    if not (np.all(np.isfinite(loB)) and np.all(np.isfinite(hiB))):
        issues.append("modelB has non-finite limits")

    # ----- Check 3: FK fidelity -----
    rng = np.random.default_rng(12345)
    lo = loA
    hi = hiA

    max_pos_err = 0.0
    max_rot_err = 0.0
    max_pos_err_flange = 0.0
    max_rot_err_flange = 0.0
    n_compared = 0

    for _ in range(N):
        q = rng.uniform(lo, hi)

        pin.framesForwardKinematics(modelA, dataA, q)
        pin.updateFramePlacements(modelA, dataA)
        pin.framesForwardKinematics(modelB, dataB, q)
        pin.updateFramePlacements(modelB, dataB)

        # TCP
        Ma = dataA.oMf[tcpA]
        Mb = dataB.oMf[tcpB]
        dpos = np.linalg.norm(Ma.translation - Mb.translation)
        Rrel = Ma.rotation @ Mb.rotation.T
        drot = np.linalg.norm(pin.log3(Rrel))
        max_pos_err = max(max_pos_err, dpos)
        max_rot_err = max(max_rot_err, drot)

        # Flange
        Fa = dataA.oMf[flangeA]
        Fb = dataB.oMf[flangeB]
        dposf = np.linalg.norm(Fa.translation - Fb.translation)
        Rrelf = Fa.rotation @ Fb.rotation.T
        drotf = np.linalg.norm(pin.log3(Rrelf))
        max_pos_err_flange = max(max_pos_err_flange, dposf)
        max_rot_err_flange = max(max_rot_err_flange, drotf)

        n_compared += 1

    overall_pos = max(max_pos_err, max_pos_err_flange)
    overall_rot = max(max_rot_err, max_rot_err_flange)

    RED_FLAG_POS = 1e-8
    RED_FLAG_ROT = 1e-8
    fk_ok = overall_pos < RED_FLAG_POS and overall_rot < RED_FLAG_ROT
    if not fk_ok:
        issues.append(
            f"FK errors exceed numerical-zero threshold: "
            f"pos={overall_pos:.3e} rot={overall_rot:.3e}"
        )

    verdict = (
        "IDENTICAL"
        if (joint_order_match and limits_match and fk_ok and not issues)
        else "MISMATCH"
    )

    result = {
        "n_compared": n_compared,
        "joint_order_match": joint_order_match,
        "limits_match": limits_match,
        "namesA": namesA,
        "namesB": namesB,
        "tcp_max_position_error_m": max_pos_err,
        "tcp_max_rotation_error_rad": max_rot_err,
        "flange_max_position_error_m": max_pos_err_flange,
        "flange_max_rotation_error_rad": max_rot_err_flange,
        "max_position_error_m": overall_pos,
        "max_rotation_error_rad": overall_rot,
        "lowerA": loA.tolist(),
        "upperA": hiA.tolist(),
        "lowerB": loB.tolist(),
        "upperB": hiB.tolist(),
        "verdict": verdict,
        "issues": issues,
    }
    print("RESULT_JSON_BEGIN")
    print(json.dumps(result, indent=2))
    print("RESULT_JSON_END")


if __name__ == "__main__":
    main()
