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

import math
from copy import deepcopy
from dataclasses import replace

from mjlab.managers import CurriculumTermCfg, EventTermCfg, MetricsTermCfg, RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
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


def _set_roulade_diag_groups(env, env_ids, *, groups):
    """Startup event: servo-joint index groups for the per-group limit-hit metric."""
    del env_ids
    env._roulade_dof_groups = {name: tuple(ids) for name, ids in groups.items()}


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

    # 4b. Élan / momentum bootstrap for STANDING spawns. Diagnostics at iter
    # 4621: the second half is solved (landing_composite 2.52, sharp 1.26) but
    # standing spawns stall head-down — roulade_progress 0.94 and
    # roulade_head_pivot 0.10. head_roll (0.19 kg) + rear_module (0.13 kg) are
    # a heavy pivot/counterweight, so a standstill roll-over is too costly to
    # discover. Stage 0 gives standing spawns a forward base velocity + forward
    # pitch nudge to bootstrap discovery; section 8 then ANNEALS this élan to
    # zero, because the real runtime (`robot do roulade`) always starts from a
    # standstill with no momentum to hand off.
    reset["forward_vel_range"] = (0.0, 0.25)
    reset["standing_omega_range"] = (0.0, 1.5)

    # 5. Head CoM randomization + foot friction use wonderduck conventions.
    cfg.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODY_NAMES
    cfg.events["foot_friction"].params["ranges"] = (0.4, 1.5)
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = tuple(
        name for side in ("left", "right") for name in foot_collision_geom_names(side)
    )

    # 6. Wonderduck retune: microduck's action_rate ramp to -0.4 crushes the
    # roll on wonderduck (Episode_Reward/action_rate_l2 ~ -0.77 at weight -0.4,
    # roll stalls at ~1/3 of a turn), while flat -0.1 breeds violence (raw
    # action rate ~9.3, roulade_sagittal ~ -0.38). Use the middle: ramp to -0.2
    # and cap there instead of stepping up to -0.4.
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0,          "weight": -0.1},
        {"step": 1500 * 24,  "weight": -0.2},
        {"step": 3000 * 24,  "weight": -0.2},
    ]

    # 7. Head-pivot shaping retune. Wonderduck's head_roll is the heaviest body
    # (0.19 kg) and the over-the-head pivot is expensive, so the dense
    # head-contact signal matters — but the earlier flat weight boost to 1.5
    # did NOT move it (roulade_head_pivot ~0.10 at iter 4621): the term is
    # gated by clamp(ω_fwd / rate_norm), so at the head-down stall (ω≈0) it
    # pays 0 and gives no gradient to START the pivot. The lever is the gate,
    # not the weight: lower rate_norm 2.0 -> 1.0 (doubles ∂reward/∂ω at small
    # rotation) and open the window earlier (angle_lo 30° -> 15°).
    # Sim2real run 2: hardware stalls head-down at 60-90° because the policy
    # never learned to tuck/kick off the floor (feet_off ~0.027), so raise the
    # tuck/pivot weights to FORCE the leg kick that generates the angular
    # momentum. head_pivot weight 1.5 -> 2.0.
    cfg.rewards["roulade_head_pivot"].weight = 2.0
    cfg.rewards["roulade_head_pivot"].params["rate_norm"] = 1.0
    cfg.rewards["roulade_head_pivot"].params["angle_lo"] = math.radians(15.0)

    # 8. Anneal the élan to zero so the FINAL policy rolls from a standstill.
    # The runtime has no walk→roulade hand-off: `robot do roulade` always starts
    # from standing with zero momentum, so an élan-dependent checkpoint is not
    # deployable. Keep the stage-0 élan to bootstrap the roll, then ramp it out
    # (event_param_curriculum mutates the live reset term).
    cfg.curriculum["roulade_elan"] = CurriculumTermCfg(
        func=microduck_mdp.event_param_curriculum,
        params={
            "event_name": "set_roulade_state",
            "param_stages": [
                {"step": 0,         "params": {"forward_vel_range": (0.0, 0.25), "standing_omega_range": (0.0, 1.5)}},
                {"step": 4000 * 24, "params": {"forward_vel_range": (0.0, 0.08), "standing_omega_range": (0.0, 0.4)}},
                {"step": 7000 * 24, "params": {"forward_vel_range": (0.0, 0.0),  "standing_omega_range": (0.0, 0.0)}},
            ],
        },
    )

    # 9. Tripod-break shaping (standstill deployability). The stall is a
    # head+feet tripod at ~90-120° with ω≈0; a roll needs the feet OFF the floor
    # (tuck/kick) to pivot over the heavy head. Pay the (head-contact ×
    # feet-off × forward-rate) combo in the over-the-head window — rate-gated so
    # a motionless headstand cannot farm it. Complements the head_pivot retune.
    # Sim2real run 2: boost weight 0.5 -> 1.5 so the policy is forced to actually
    # kick the feet off the floor (it was ~0.027, never learned).
    cfg.rewards["roulade_feet_off"] = RewardTermCfg(
        func=microduck_mdp.roulade_feet_off,
        weight=1.5,
        params={
            "feet_sensor_name": "feet_ground_contact",
            "head_sensor_name": "head_ground_contact",
            "angle_lo": math.radians(60.0),
            "angle_hi": math.radians(180.0),
            "rate_norm": 1.0,
        },
    )

    # 10. Diagnostic metrics (cfg.metrics -> Episode_Metrics/diag/*).
    #     Measurement-only: no effect on the reward or the policy. Joint group
    #     indices are canonical servo indices (wonderduck has 14 limited hinges,
    #     no passive joints): ankle=(4,13) knee=(3,12) hip=(0,1,2,9,10,11)
    #     neck=(5,6,7,8). The standing/midroll split also writes
    #     Metrics/mean_reward_* and phase splits into extras['log']
    #     (MetricsManager cannot condition on spawn type).
    cfg.events["set_roulade_diag_groups"] = EventTermCfg(
        func=_set_roulade_diag_groups,
        mode="startup",
        params={
            "groups": {
                "ankle": (4, 13),
                "knee": (3, 12),
                "hip": (0, 1, 2, 9, 10, 11),
                "neck": (5, 6, 7, 8),
            }
        },
    )
    _diag_metrics = {
        "diag/omega_at_head_contact": dict(
            func=microduck_mdp.roulade_diag_omega_at_head, reduce="last"
        ),
        "diag/omega_peak": dict(
            func=microduck_mdp.roulade_diag_omega_peak, reduce="last"
        ),
        "diag/omega_decay_60_90": dict(
            func=microduck_mdp.roulade_diag_omega_decay_60_90, reduce="last"
        ),
        "diag/action_saturation": dict(
            func=microduck_mdp.roulade_diag_action_saturation, reduce="mean"
        ),
        "diag/dof_limit_hits_ankle": dict(
            func=microduck_mdp.roulade_diag_dof_limit_hits,
            params={"group_index": 0}, reduce="last",
        ),
        "diag/dof_limit_hits_knee": dict(
            func=microduck_mdp.roulade_diag_dof_limit_hits,
            params={"group_index": 1}, reduce="last",
        ),
        "diag/dof_limit_hits_hip": dict(
            func=microduck_mdp.roulade_diag_dof_limit_hits,
            params={"group_index": 2}, reduce="last",
        ),
        "diag/dof_limit_hits_neck": dict(
            func=microduck_mdp.roulade_diag_dof_limit_hits,
            params={"group_index": 3}, reduce="last",
        ),
        "diag/stall_rate": dict(
            func=microduck_mdp.roulade_diag_stall, reduce="last"
        ),
        "diag/split_reward": dict(
            func=microduck_mdp.roulade_diag_split_reward, reduce="last"
        ),
    }
    for _name, _kw in _diag_metrics.items():
        cfg.metrics[_name] = MetricsTermCfg(**_kw)

    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 1 if play else 4096
    cfg.seed = agent.seed = 42
    agent.resume = False
    agent.load_run = agent.load_checkpoint = ""
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.experiment_name = "wonderduck_roulade"
    agent.run_name = "roulade"
    return cfg, agent
