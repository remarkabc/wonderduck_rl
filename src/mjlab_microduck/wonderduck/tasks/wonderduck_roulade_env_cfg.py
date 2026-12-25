"""Roulade (forward roll) recipe for the wonderduck robot.

Ports the microduck forward-roll task (``microduck_roulade_env_cfg``) to the
wonderduck robot: identical reward stack, 61D obs layout, reverse-curriculum
resets and symmetry, with the microduck-only geometry swapped for wonderduck:

  * robot: the "ground" contact profile (``make_wonderduck_contact_robot_cfg``)
    -- this is what ``contact_profiles.policy_contact_profile`` maps the
    ``roulade`` role to;
  * head-ground pivot: wonderduck head collision geoms instead of ``jaw_soft``;
  * standing height: ``WONDERDUCK_HOME_BASE_HEIGHT`` instead of ``STAND_Z``;
  * head-top axis: re-measured for the wonderduck ``head_roll`` body.
"""

from copy import deepcopy
from dataclasses import replace

from mjlab.managers import EventTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.tasks.microduck_roulade_env_cfg import (
    MicroduckRouladeRlCfg,
    make_microduck_roulade_env_cfg,
)
from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration
from mjlab_microduck.wonderduck.robot.resources import require_current_calibration
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (
    WONDERDUCK_HOME_BASE_HEIGHT,
    make_wonderduck_contact_robot_cfg,
)
from mjlab_microduck.wonderduck.robot.wonderduck_contact import foot_collision_geom_names
from mjlab_microduck.wonderduck.tasks.geometry import HEAD_BODY_NAMES

# World-up expressed in ``head_roll``'s LOCAL frame at HOME (the wonderduck
# equivalent of the microduck ``_HEAD_TOP_AXIS``). Measured at HOME with
# ``scripts/measure_roulade_head_axis.py`` (world = R @ local, so this is
# R.T @ +z). Feeds mdp._head_top_down -> the head-top latch that gates the
# landing annuity, so it must be the wonderduck measurement, not microduck's.
WONDERDUCK_HEAD_TOP_AXIS = (0.0613, 0.0, 0.9981)

# Head collision geoms the "ground" contact profile adds (add_ground_contacts).
_WONDERDUCK_HEAD_GEOM_PATTERN = (
    r"^(head_roll_ground_collision|mouth_ground_collision|head_bottom_ground_collision)$"
)


def _set_roulade_head(env, env_ids, *, head_body, head_axis):
    """Startup event: tell mdp._head_top_down which body/axis is the head top."""
    del env_ids
    env._roulade_head_body = head_body
    env._roulade_head_axis = tuple(head_axis)


def make_roulade_config(*, play=False):
    cfg = deepcopy(make_microduck_roulade_env_cfg(play=play))
    agent = deepcopy(MicroduckRouladeRlCfg)

    # 1. Official calibrated actuator on the "ground" contact robot.
    official_actuator, = deepcopy(cfg.scene.entities["robot"].articulation.actuators)
    parameters = require_current_calibration()
    official_actuator = replace(
        official_actuator, motor_name=None, model=None, json_path=str(parameters)
    )
    robot = make_wonderduck_contact_robot_cfg()
    robot.articulation = replace(robot.articulation, actuators=(official_actuator,))
    cfg.scene.entities = {"robot": robot}
    configure_calibration(cfg, parameters, "official")  # DELAY_STEPS["official"] = (3, 6)

    # 2. Head-ground pivot -> wonderduck head geoms (sensor name is load-bearing).
    head_sensor = ContactSensorCfg(
        name="head_ground_contact",
        primary=ContactMatch(
            mode="geom", pattern=_WONDERDUCK_HEAD_GEOM_PATTERN, entity="robot"
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    cfg.scene.sensors = tuple(
        head_sensor if s.name == "head_ground_contact" else s for s in cfg.scene.sensors
    )

    # 3. Head geometry for the over-the-head latch (mdp._head_top_down).
    cfg.events["set_roulade_head"] = EventTermCfg(
        func=_set_roulade_head,
        mode="startup",
        params={"head_body": "head_roll", "head_axis": WONDERDUCK_HEAD_TOP_AXIS},
    )

    # 4. Wonderduck standing height everywhere microduck used STAND_Z.
    z = WONDERDUCK_HOME_BASE_HEIGHT
    for name, field in (
        ("roulade_landing_composite", "target_height"),
        ("roulade_height_after_roll", "target_height"),
        ("roulade_landing_sharp", "target_height"),
        ("roulade_stand_tax", "target_height"),
        ("roulade_rise_velocity", "max_height"),
    ):
        cfg.rewards[name].params[field] = z + (0.01 if field == "max_height" else 0.0)

    cfg.events["reset_base"].params["pose_range"]["z"] = (z - 0.005, z + 0.005)
    reset = cfg.events["set_roulade_state"].params
    reset["standing_z_min"] = z - 0.005
    reset["standing_z_max"] = z + 0.005
    # Height gates below the standing reference also track wonderduck's home
    # height: delta = WONDERDUCK_HOME_BASE_HEIGHT - microduck STAND_Z (0.115).
    delta = z - 0.115
    reset["midroll_z_min"] += delta
    reset["midroll_z_max"] += delta
    cfg.rewards["arrival_damping"].params["height_low"] += delta
    cfg.rewards["arrival_damping"].params["height_high"] += delta

    # 5. Head CoM randomization + foot friction use wonderduck conventions.
    cfg.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODY_NAMES
    cfg.events["foot_friction"].params["ranges"] = (0.4, 1.5)
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = tuple(
        name for side in ("left", "right") for name in foot_collision_geom_names(side)
    )

    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 1 if play else 4096
    cfg.seed = agent.seed = 42
    agent.resume = False
    agent.load_run = agent.load_checkpoint = ""
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.experiment_name = "wonderduck_roulade"
    agent.run_name = "roulade"
    return cfg, agent
