"""Measure the wonderduck head-top axis for the roulade head latch.

The microduck roulade hard-codes ``_HEAD_TOP_AXIS = (0.882, 0.0, 0.471)`` --
world-up expressed in ``jaw_soft``'s local frame with the robot settled at HOME.
The wonderduck equivalent uses the ``head_roll`` body, so its axis must be
re-measured once and pasted into ``WONDERDUCK_HEAD_TOP_AXIS`` in
``wonderduck_roulade_env_cfg.py``.

The latch (``mdp._head_top_down``) additionally requires the head-top axis to
point at the floor (axis world-z < -0.3) while the trunk is pitched over the
head, which only happens under the chin tuck. Pass ``--tuck`` to sweep the trunk
pitch at the tuck pose (the head part of the mid-roll ``TUCK_OVERRIDES``:
neck_pitch -1, head_pitch +1) and print the landing axis world-z, so we can see
whether the flat-top plant the latch needs is physically reachable.

Usage::

    uv run scripts/measure_roulade_head_axis.py [--body head_roll]
    uv run scripts/measure_roulade_head_axis.py --tuck
"""

import argparse
import math

import mujoco

from mjlab_microduck.wonderduck.robot.resources import SCENE_XML

# Chin-tuck joint values (the head part of microduck_roulade_env_cfg
# TUCK_OVERRIDES) that put the flat head top on the floor.
TUCK_JOINTS = (("neck_pitch", -1.0), ("head_pitch", 1.0))
# Latch threshold in mdp._head_top_down: the latch fires when axis_world_z < -this.
HEAD_TOP_DOWN_MIN = 0.3


def _set_root_pitch(data, pitch_deg):
    """Pitch the free root forward (about +y) by ``pitch_deg`` (face-down = +90)."""
    theta = math.radians(pitch_deg)
    data.qpos[3] = math.cos(theta * 0.5)   # qw
    data.qpos[4] = 0.0
    data.qpos[5] = math.sin(theta * 0.5)   # qy (forward pitch about body +y)
    data.qpos[6] = 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", default="head_roll", help="head body name")
    parser.add_argument("--keyframe", default="home", help="HOME keyframe name")
    parser.add_argument(
        "--tuck",
        action="store_true",
        help="also sweep trunk pitch at the chin-tuck pose (latch check)",
    )
    parser.add_argument(
        "--tuck-pitch-deg",
        type=float,
        nargs="+",
        default=(90.0, 100.0, 110.0, 120.0, 130.0),
        help="trunk pitch angles (deg) to test with --tuck",
    )
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, args.keyframe)
    if key_id < 0:
        raise SystemExit(f"Keyframe not found: {args.keyframe}")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, args.body)
    if body_id < 0:
        raise SystemExit(f"Body not found: {args.body}")

    rotation = data.xmat[body_id].reshape(3, 3)  # world = R @ local
    axis_local = rotation.T @ (0.0, 0.0, 1.0)    # world-up in the body's frame
    print("WONDERDUCK_HEAD_TOP_AXIS =",
          tuple(round(float(value), 4) for value in axis_local))

    if not args.tuck:
        return

    # Apply the chin tuck, then sweep trunk pitch: the head-top axis world-z is
    # (R @ axis_local)_z, and the latch fires when it drops below -HEAD_TOP_DOWN_MIN.
    for jname, q in TUCK_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0:
            raise SystemExit(f"Joint not found: {jname}")
        data.qpos[model.jnt_qposadr[jid]] = q

    print(f"chin-tuck {dict(TUCK_JOINTS)}; "
          f"latch requires axis_world_z < -{HEAD_TOP_DOWN_MIN}")
    for deg in args.tuck_pitch_deg:
        _set_root_pitch(data, deg)
        mujoco.mj_forward(model, data)
        rot = data.xmat[body_id].reshape(3, 3)
        axis_world_z = float((rot @ axis_local)[2])
        fires = axis_world_z < -HEAD_TOP_DOWN_MIN
        print(f"  trunk pitch {deg:5.1f} deg -> axis_world_z {axis_world_z:+.3f}"
              f"  latch {'FIRES' if fires else 'no'}")


if __name__ == "__main__":
    main()
