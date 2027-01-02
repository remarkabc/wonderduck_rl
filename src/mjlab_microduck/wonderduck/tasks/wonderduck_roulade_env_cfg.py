"""Roulade (forward roll) recipe for the wonderduck robot — consolidated stack.

Ports the microduck forward-roll task (``microduck_roulade_env_cfg``) to the
wonderduck robot, with a CONSOLIDATED reward stack (one term per message) and a
compact diag-metric set:

  * robot: the "ground" contact profile (``make_wonderduck_contact_robot_cfg``)
    -- what ``contact_profiles.policy_contact_profile`` maps ``roulade`` to;
  * head-ground pivot: wonderduck head collision geoms instead of ``jaw_soft``;
  * head-top axis: ``WONDERDUCK_HEAD_TOP_AXIS`` on the ``head_roll`` body (the
    crown latch);
  * standing height: ``WONDERDUCK_HOME_BASE_HEIGHT`` instead of ``STAND_Z``;
  * DR / obs-noise: wonderduck (velocity/standup) conventions;
  * élan: forward velocity + pitch momentum for standing spawns, annealed to 0.

Reward stack (consolidated — see docs/plans/2027-01-02-crown-roulade-training.md):
  roulade_progress · roulade_head_pivot · roulade_launch · roulade_tumble_speed
  roulade_landing · roulade_stand_tax · roulade_rise_velocity · roulade_stall_tax
  roulade_head_action_l2 · roulade_plane · action_rate_l2 · neck_action_rate_l2
  gentle_landing · self_collisions · arrival_damping (+ base regularisers).
"""

import math
from copy import deepcopy
from dataclasses import replace

import torch

from mjlab.managers import CurriculumTermCfg, EventTermCfg, MetricsTermCfg, RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_roulade_env_cfg import (
    LANDING_GATE_HI,
    LANDING_GATE_LO,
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
# R.T @ +z). Feeds mdp._head_top_down -> the crown latch that gates the landing
# annuity, so it must be the wonderduck measurement, not microduck's.
WONDERDUCK_HEAD_TOP_AXIS = (0.0613, 0.0, 0.9981)

# Head collision geoms the "ground" contact profile adds (add_ground_contacts).
_WONDERDUCK_HEAD_GEOM_PATTERN = (
    r"^(head_roll_ground_collision|mouth_ground_collision|head_bottom_ground_collision)$"
)

_LEG_JOINTS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
_NECK_JOINTS = (5, 6, 7, 8)


def _set_roulade_head(env, env_ids, *, head_body, head_axis):
    """Startup event: tell mdp._head_top_down which body/axis is the head top."""
    del env_ids
    env._roulade_head_body = head_body
    env._roulade_head_axis = tuple(head_axis)


def _set_roulade_diag_groups(env, env_ids, *, groups):
    """Startup event: servo-joint index groups for the per-group limit-hit metric."""
    del env_ids
    env._roulade_dof_groups = {name: tuple(ids) for name, ids in groups.items()}
    # If the lazy roulade state already allocated its hit counter with the
    # 4-group default, resize it to match the configured group count.
    if hasattr(env, "_roulade_dof_hits") and env._roulade_dof_hits.shape[1] != len(groups):
        env._roulade_dof_hits = torch.zeros(
            (env.num_envs, len(groups)), dtype=torch.long, device=env.device
        )


def make_roulade_config(*, play=False):
    cfg = deepcopy(make_microduck_roulade_env_cfg(play=play))
    agent = deepcopy(MicroduckRouladeRlCfg)
    z = WONDERDUCK_HOME_BASE_HEIGHT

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

    # 1b. Contact budget. The full-contact robot (70 collision geoms) plus the
    #     added ground contacts overflows the inherited microduck nconmax=35
    #     when the head, body and legs all touch during the roll (dropped
    #     contacts -> unstable whip). The broadphase overflow only needs ~36,
    #     so 64 clears it with headroom. Do NOT raise to 200: mujoco_warp sizes
    #     the CCD buffers as nconmax * nworld * nmaxpolygon (172 for the head
    #     mesh), which at 8192 envs is ~26 GB of CCD buffers -> CUDA OOM on a
    #     24 GB GPU (64 is ~8 GB).
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 64)

    # 2. Head-ground pivot -> wonderduck head geoms (sensor name load-bearing).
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

    # 2b. All-foot sensor for roulade_launch (whole foot, plate + upper). Keep
    #     feet_ground_contact plate-only for the critic obs shape (unchanged).
    _wonderduck_foot_geoms = tuple(
        name for side in ("left", "right") for name in foot_collision_geom_names(side)
    )
    feet_all_sensor = ContactSensorCfg(
        name="feet_ground_contact_all",
        primary=ContactMatch(
            mode="geom",
            pattern="^(" + "|".join(_wonderduck_foot_geoms) + ")$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (feet_all_sensor,)

    # 3. Crown geometry: tell mdp._head_top_down the wonderduck head body/axis.
    cfg.events["set_roulade_head"] = EventTermCfg(
        func=_set_roulade_head,
        mode="startup",
        params={"head_body": "head_roll", "head_axis": WONDERDUCK_HEAD_TOP_AXIS},
    )

    # 4. Collapse the microduck reward stack to the compact consolidated one.
    for _name in (
        "roulade_landing_composite",
        "roulade_upright_after_roll",
        "roulade_height_after_roll",
        "roulade_landing_sharp",
        "roulade_sagittal",
        "roulade_lateral_vel",
        "roulade_flatness",
        "roulade_overspeed",
    ):
        cfg.rewards.pop(_name, None)

    cfg.rewards["roulade_landing"] = RewardTermCfg(
        func=microduck_mdp.roulade_landing,
        weight=6.0,
        params={
            "target_height": z,
            "joint_indices": _LEG_JOINTS,
            "height_std": 0.04,
            "upright_std": 0.40,
            "pose_std": 0.40,
            "gate_lo": LANDING_GATE_LO,
            "gate_hi": LANDING_GATE_HI,
            "sharp_height_std": 0.015,
            "sharp_upright_std": 0.3,
            "target_overrides": None,
        },
    )
    cfg.rewards["roulade_plane"] = RewardTermCfg(
        func=microduck_mdp.roulade_plane,
        weight=-0.5,
        params={"flatness_w": 0.5, "lateral_vel_w": 0.5, "sagittal_w": 0.1},
    )
    cfg.rewards["roulade_tumble_speed"] = RewardTermCfg(
        func=microduck_mdp.roulade_tumble_speed,
        weight=1.0,
        params={
            "target_omega": 4.5,
            "tol": 1.5,
            "window_lo": math.radians(10.0),
            "window_hi": math.radians(300.0),
            "omega_whip": 4.5,
            "whip_weight": 1.0,
        },
    )
    # Iteration 7: launch 4.0 -> 6.0. The head tweaks (Iterations 5-6) only
    # chased the symptom. The root cause is the dead launch: diag/launch ~0.008
    # (countermovement -1 deg) — the legs never push, so the policy whips the
    # head (peak w 5.36) and over-tucks it (head_pitch 44.5 deg) to substitute
    # for the missing momentum. Strengthen the leg push so momentum comes from
    # the legs, not the head.
    cfg.rewards["roulade_launch"] = RewardTermCfg(
        func=microduck_mdp.roulade_launch,
        weight=6.0,
        params={
            "feet_sensor_name": "feet_ground_contact",
            "angle_lo": 0.0,
            "angle_hi": math.radians(60.0),
            "force_span": 1.0,
            "vz_scale": 0.25,
            "windup_omega": 2.0,
            "windup_frontier": math.radians(20.0),
        },
    )
    cfg.rewards["roulade_stall_tax"] = RewardTermCfg(
        func=microduck_mdp.roulade_stall_tax,
        weight=-0.5,
        params={
            "angle_lo": math.radians(50.0),
            "angle_hi": math.radians(140.0),
            "omega_zero": 0.5,
        },
    )
    # Iteration 6: post-roll head recenter -0.8 -> -1.5. The resume_6 anneal
    # showed -0.8 is overwhelmed as momentum drains: head_pitch crept 40.5° ->
    # 45.8° and the recenter crashed 96.9% -> 37.9% by iter 5000 (élan 0.12).
    # Roughly double the post-roll pull to drag head_pitch back under 40° while
    # head_pivot 2.5 strengthens the crown. Gated to 260-330° (require_head), so
    # it still cannot fight the roll-time crown tuck.
    cfg.rewards["roulade_head_action_l2"] = RewardTermCfg(
        func=microduck_mdp.roulade_head_action_l2,
        weight=-1.5,
        params={"deadband": 0.1, "joint_indices": _NECK_JOINTS},
    )
    # Feet-off kick (ported from dev's final stack): reward lifting the feet
    # while the head is planted and rotating forward (60-180°), clearing the
    # head+feet tripod so the body pivots over the crown.
    cfg.rewards["roulade_feet_off"] = RewardTermCfg(
        func=microduck_mdp.roulade_feet_off,
        weight=1.5,
        params={
            "feet_sensor_name": "feet_ground_contact_all",
            "head_sensor_name": "head_ground_contact",
            "angle_lo": math.radians(60.0),
            "angle_hi": math.radians(180.0),
            "rate_norm": 1.0,
        },
    )
    cfg.rewards["neck_action_rate_l2"] = RewardTermCfg(
        func=microduck_mdp.neck_action_rate_l2, weight=-0.5
    )

    # 5. Wonderduck standing height + head-pivot retune on the kept terms.
    # Iteration 7: head_pivot REVERTED 2.5 -> 2.0. The 2.5 bump (Iteration 6)
    # over-tucked (head_pitch 44.5 deg) and cut the recenter to 62.9% without
    # helping the crown (66.5%). Back to the recipe anchor; the momentum fix is
    # now on roulade_launch (6.0, above), and head_action_l2 -1.5 holds the
    # post-roll recenter.
    # See docs/plans/2027-01-02-crown-roulade-training.md.
    cfg.rewards["roulade_head_pivot"].weight = 2.0
    cfg.rewards["roulade_head_pivot"].params["rate_norm"] = 1.0
    cfg.rewards["roulade_head_pivot"].params["angle_lo"] = math.radians(15.0)
    cfg.rewards["roulade_stand_tax"].params["target_height"] = z
    cfg.rewards["roulade_rise_velocity"].params["max_height"] = z + 0.01

    # reset / arrival heights track the wonderduck home height.
    cfg.events["reset_base"].params["pose_range"]["z"] = (z - 0.005, z + 0.005)
    reset = cfg.events["set_roulade_state"].params
    reset["standing_z_min"] = z - 0.005
    reset["standing_z_max"] = z + 0.005
    delta = z - 0.115
    reset["midroll_z_min"] += delta
    reset["midroll_z_max"] += delta
    cfg.rewards["arrival_damping"].params["height_low"] += delta
    cfg.rewards["arrival_damping"].params["height_high"] += delta

    # 6. Élan (momentum bootstrap for STANDING spawns), annealed to 0 later.
    reset["forward_vel_range"] = (0.0, 0.25)
    reset["standing_omega_range"] = (0.0, 1.5)

    # 7. Head CoM randomization + foot friction use wonderduck conventions.
    cfg.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODY_NAMES
    cfg.events["foot_friction"].params["ranges"] = (0.2, 1.0)
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = _wonderduck_foot_geoms

    # 8. Sim2real observation-noise parity with the other Wonderduck tasks.
    for _name, _amp in (
        ("base_ang_vel", 0.06),
        ("projected_gravity", 0.03),
        ("joint_pos", 0.01),
    ):
        _term = cfg.observations["actor"].terms[_name]
        _term.noise = replace(_term.noise, n_min=-_amp, n_max=_amp)
    if "critic" in cfg.observations:
        _cterms = cfg.observations["critic"].terms
        if "joint_pos" in _cterms:
            _cterms["joint_pos"].noise = replace(
                _cterms["joint_pos"].noise, n_min=-0.01, n_max=0.01
            )

    # 9. action_rate: cap at -0.2 (microduck's -0.4 ramp crushed the roll).
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0,         "weight": -0.1},
        {"step": 1500 * 24, "weight": -0.2},
        {"step": 3000 * 24, "weight": -0.2},
    ]

    # 10. Anneal the élan to zero so the FINAL policy rolls from a standstill.
    cfg.curriculum["roulade_elan"] = CurriculumTermCfg(
        func=microduck_mdp.event_param_curriculum,
        params={
            "event_name": "set_roulade_state",
            "param_stages": [
                {"step": 0,         "params": {"forward_vel_range": (0.0, 0.25), "standing_omega_range": (0.0, 1.5)}},
                # Iteration 4: smooth the 4000->7000 cut (was one 4x drop at
                # 4000) into 3 steps. The single cliff crashed the crown latch
                # 94.6%->42.4% as the policy settled into a forehead-first roll;
                # a gentler ramp lets the crown entry re-adapt. Zero-élan timing
                # is unchanged (7000).
                {"step": 4000 * 24, "params": {"forward_vel_range": (0.0, 0.18), "standing_omega_range": (0.0, 1.0)}},
                {"step": 5000 * 24, "params": {"forward_vel_range": (0.0, 0.12), "standing_omega_range": (0.0, 0.7)}},
                {"step": 6000 * 24, "params": {"forward_vel_range": (0.0, 0.06), "standing_omega_range": (0.0, 0.3)}},
                {"step": 7000 * 24, "params": {"forward_vel_range": (0.0, 0.0),  "standing_omega_range": (0.0, 0.0)}},
            ],
        },
    )

    # 11. Compact diag metrics (renamed set): crown latch + whip + launch + speed.
    cfg.events["set_roulade_diag_groups"] = EventTermCfg(
        func=_set_roulade_diag_groups,
        mode="startup",
        params={
            "groups": {
                "neck_pitch": (5,),
                "head_pitch": (6,),
                "head_yaw": (7,),
                "head_roll": (8,),
            }
        },
    )
    _launch_params = dict(cfg.rewards["roulade_launch"].params)
    _speed_params = dict(cfg.rewards["roulade_tumble_speed"].params)
    _diag_metrics = {
        "diag/omega_peak": dict(func=microduck_mdp.roulade_diag_omega_peak, reduce="last"),
        "diag/omega_at_head": dict(
            func=microduck_mdp.roulade_diag_omega_at_head, reduce="last"
        ),
        "diag/dof_limit_hits_neck_pitch": dict(
            func=microduck_mdp.roulade_diag_dof_limit_hits,
            params={"group_index": 0}, reduce="last",
        ),
        "diag/dof_limit_hits_head_pitch": dict(
            func=microduck_mdp.roulade_diag_dof_limit_hits,
            params={"group_index": 1}, reduce="last",
        ),
        "diag/dof_limit_hits_head_yaw": dict(
            func=microduck_mdp.roulade_diag_dof_limit_hits,
            params={"group_index": 2}, reduce="last",
        ),
        "diag/dof_limit_hits_head_roll": dict(
            func=microduck_mdp.roulade_diag_dof_limit_hits,
            params={"group_index": 3}, reduce="last",
        ),
        "diag/stall": dict(func=microduck_mdp.roulade_diag_stall, reduce="last"),
        "diag/launch": dict(
            func=microduck_mdp.roulade_diag_launch, params=_launch_params, reduce="mean"
        ),
        "diag/tumble_speed": dict(
            func=microduck_mdp.roulade_diag_tumble_speed,
            params=_speed_params, reduce="mean",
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
