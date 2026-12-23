"""Measure the wonderduck head-top axis for the roulade head latch.

The microduck roulade hard-codes ``_HEAD_TOP_AXIS = (0.882, 0.0, 0.471)`` --
world-up expressed in ``jaw_soft``'s local frame with the robot settled at HOME.
The wonderduck equivalent uses the ``head_roll`` body, so its axis must be
re-measured once and pasted into ``WONDERDUCK_HEAD_TOP_AXIS`` in
``wonderduck_roulade_env_cfg.py``.

Usage::

    uv run scripts/measure_roulade_head_axis.py [--body head_roll]
"""

import argparse

import mujoco

from mjlab_microduck.wonderduck.robot.resources import SCENE_XML


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", default="head_roll", help="head body name")
    parser.add_argument("--keyframe", default="home", help="HOME keyframe name")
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


if __name__ == "__main__":
    main()
