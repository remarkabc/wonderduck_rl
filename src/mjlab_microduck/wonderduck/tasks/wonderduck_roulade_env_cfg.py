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

import torch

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
    # If the lazy roulade state already allocated its hit counter (default 4
    # groups), resize it to match the configured group count.
    if hasattr(env, "_roulade_dof_hits") and env._roulade_dof_hits.shape[1] != len(groups):
        env._roulade_dof_hits = torch.zeros(
            (env.num_envs, len(groups)), dtype=torch.long, device=env.device
        )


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

    # 2b. Bug #3 fix WITHOUT changing the critic observation. feet_ground_contact
    #     feeds the critic's privileged foot_air_time / foot_contact /
    #     foot_contact_forces obs, whose shape is N_primary * num_slots: widening
    #     it from 2 -> 4 geoms silently grew the critic obs 74 -> 84 and broke
    #     --init-checkpoint resume. So keep feet_ground_contact plate-only and add
    #     a SEPARATE all-foot sensor that ONLY roulade_feet_off reads: the reward
    #     still needs the whole foot (plate + upper) to be airborne.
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
    #    Retune 4 (upside-down apex stall): lower the foot-friction DR range
    #    (0.4, 1.5) -> (0.2, 1.0) so the sim forces a stronger, more deliberate
    #    push (the real floor may be slicker than the old range assumed).
    cfg.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODY_NAMES
    cfg.events["foot_friction"].params["ranges"] = (0.2, 1.0)
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = tuple(
        name for side in ("left", "right") for name in foot_collision_geom_names(side)
    )

    # 5b. Sim2real observation-noise parity with the other Wonderduck tasks
    #     (wonderduck_velocity_env_cfg / standup): microduck roulade's values
    #     (±0.03 / ±0.01 / ±0.001) are far tighter than Wonderduck's standard
    #     (±0.06 / ±0.03 / ±0.01, plus critic joint_pos ±0.01).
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
            "feet_sensor_name": "feet_ground_contact_all",
            "head_sensor_name": "head_ground_contact",
            "angle_lo": math.radians(60.0),
            "angle_hi": math.radians(180.0),
            "rate_norm": 1.0,
        },
    )

    # 9a. Feet-launch momentum (standstill deployability). The stall is the
    #     head+feet tripod at ~60-120 deg with omega~0; feet_off only pays once
    #     the feet are OFF and omega>0, so at that stall it pays 0 and gives no
    #     gradient to START the kick. This term prices the PUSH-OFF directly:
    #     the feet ground-reaction force ABOVE body weight during the launch
    #     window (accum 0 -> 60 deg, before the head-down tripod), normalised by
    #     weight and clamped at force_span x weight. The old velocity form
    #     (forward omega while planted) rewarded the RESULT and could not see a
    #     limp push; force-based prices the leg extension that GENERATES it.
    #     Anti-farm: standing pays ~0 (F~=weight), feet-off ~0 (F~=0), window
    #     closes at 60 deg so it never pays during the tumble.
    cfg.rewards["roulade_feet_launch"] = RewardTermCfg(
        func=microduck_mdp.roulade_feet_launch,
        weight=1.5,
        params={
            "feet_sensor_name": "feet_ground_contact",
            "angle_lo": 0.0,
            "angle_hi": math.radians(60.0),
            "force_span": 1.0,
        },
    )

    # 9a2. Knee-bend JUMP launch (retune 3): reward the LEAP -- trunk upward
    #      velocity while the feet are still planted, in the launch window
    #      (accum 0 -> 60 deg). Human-style: bend knees then extend to throw
    #      the CoM UP before the feet leave the ground. A limp tip-over has
    #      vz<0 (CoM drops) and a head-whip vz~=0 -> both pay 0. Complements
    #      the force-based feet_launch (push) with the upward launch (leap).
    cfg.rewards["roulade_launch_vz"] = RewardTermCfg(
        func=microduck_mdp.roulade_launch_vz,
        weight=2.0,
        params={
            "feet_sensor_name": "feet_ground_contact",
            "angle_lo": 0.0,
            "angle_hi": math.radians(60.0),
            "vz_scale": 0.25,
        },
    )

    # 9b. Sim2real run-2 shaping: (A) pitch-rate tracking, (B) countermovement.
    # A) tame the 10 rad/s whip toward the natural tumble ~4.5 rad/s.
    cfg.rewards["roulade_pitch_track"] = RewardTermCfg(
        func=microduck_mdp.roulade_pitch_track,
        weight=1.0,
        params={
            "target_omega": 4.5,
            "tol": 1.5,
            "window_lo": math.radians(10.0),
            "window_hi": math.radians(300.0),
        },
    )
    # B) reward the backward pre-load (eval showed 0/224 wound back).
    cfg.rewards["roulade_countermovement"] = RewardTermCfg(
        func=microduck_mdp.roulade_countermovement,
        weight=1.0,
        params={
            "max_omega": 2.0,
            "frontier_lo": math.radians(20.0),
        },
    )
    # 9c. Anti-stall negative basin (design review): the 50-140° head-down tripod
    #     with ω≈0 paid nothing (rate-gated shaping = 0, landing/stand gated past
    #     260°, constant actions → 0 action-rate). Charge for camping there so the
    #     basin is net-negative and the policy is pushed to leave it.
    cfg.rewards["roulade_stall_tax"] = RewardTermCfg(
        func=microduck_mdp.roulade_stall_tax,
        weight=-0.5,
        params={
            "angle_lo": math.radians(50.0),
            "angle_hi": math.radians(140.0),
            "omega_zero": 0.5,
        },
    )

    # 9d. Sim2real run-3 whip taming. Eval of the 100%-standing-rollover policy
    #     (model_8000) shows the roll is HEAD-WHIP powered: peak ω 9.83 rad/s (vs
    #     the ~4.5 natural tumble) and dof_limit_hits_neck ~251/ep — the head
    #     flail is the roll's actual motor. That is the one remaining sim2real
    #     risk, so: (1) damp the source with a neck action-rate penalty (position-
    #     neutral: it does NOT fight the necessary chin-tuck), and (2) tighten
    #     the direct whip tax (the old 7 rad/s threshold never bit the 9.8 whip).
    cfg.rewards["neck_action_rate_l2"] = RewardTermCfg(
        func=microduck_mdp.neck_action_rate_l2,
        weight=-0.5,
    )
    cfg.rewards["roulade_overspeed"].weight = -0.5
    cfg.rewards["roulade_overspeed"].params["omega_max"] = 5.0

    # 9e. REMOVED neck_joint_pos_l2 (head_yaw|head_roll). Eval showed head_roll is
    #     a STATIC +17deg stop brace the policy holds by commanding a huge action
    #     (+7 -> +26 rad): the position is clamped at its limit, so a position
    #     penalty is a small constant (~-0.03/step) that cannot price the command
    #     and only drifted it further.
    #
    # 9f. Post-roll HEAD RECENTER: price the neck/head ACTION magnitude (offsets
    #     from HOME) once the roll is complete, so the head returns to FRONT
    #     (head_yaw~0) and LEVEL (head_roll/neck_pitch/head_pitch~0) instead of
    #     parking yawed-right / chin-down behind a clamped, unpriced command.
    #     Gated on roll completion (require_head=True) so the head whip — the
    #     roll's actual motor — stays free during the flip. v2: LIMIT-NORMALIZED
    #     + LINEAR per neck joint (norm = |action|/half_range, penalty =
    #     sum relu(norm - deadband)), so head_roll (±0.30 rad) and head_yaw
    #     (±2.09 rad) are priced fairly and the gradient stays constant down to
    #     neutral. Positive quantity; negative weight. deadband = free fraction.
    #     v3 (retune 2): joint_indices (7,8) -> (5,6,7,8). The model_10000 eval
    #     showed the head_roll whip fixed (247 -> 61 hits) but migrated to the
    #     PITCH pair (neck_pitch 0 -> 176, head_pitch 7 -> 185 hits, head thrown
    #     back +55/+83deg post-roll). Price all 4 neck joints post-roll. Still an
    #     ACTION penalty (NOT the removed POSITION head_pos_l2), so it does not
    #     pin the head to HOME; the post-roll gate keeps the flip free.
    cfg.rewards["roulade_head_action_l2"] = RewardTermCfg(
        func=microduck_mdp.roulade_head_action_l2,
        weight=-0.5,
        params={"deadband": 0.1, "joint_indices": (5, 6, 7, 8)},  # all 4 neck joints
    )
    #
    # 9g. REMOVED roulade_head_pos_l2 (post-roll PITCH position penalty on
    #     neck_pitch/head_pitch). REGRESSION REVIEW (9750 -> 11500): it was
    #     added in fix3 and tightened in fix4 (deadband 0.1 -> 0.02, weight
    #     -0.3 -> -0.4). deadband 0.02 is ~1.8deg, far tighter than the ~10deg
    #     forward-neck droop that is REQUIRED for balance (forcing neck_pitch/
    #     head_pitch to HOME post-roll drops standing 100% -> 93.3%), and it
    #     pins the head (38% of mass) to the sim default_joint_pos, the same
    #     HOME robotd checks to 1e-6 at load. That is the change that regressed
    #     model_11500 (last known-good ONNX: model_9750). Keep only the
    #     head_yaw/head_roll action penalty (9f), which recenters the head
    #     without touching the balance-critical pitch joints. Do NOT
    #     reintroduce a tight pitch position penalty.

    #
    # 9h. RETUNE (9750 -> hardware transfer). The 9750 eval showed 100% sim roll
    #     but HEAD-WHIP powered: peak omega 7.3 rad/s, dof_limit_hits_head_roll
    #     247/ep, head_roll commanded +24.6 rad and pinned at its +17deg stop,
    #     while the legs contributed nothing (countermovement reward ~0). The
    #     real robot cannot reproduce that head whip, so shift the momentum
    #     SOURCE from head_roll to the legs. Strengthen feet_launch 1.0 -> 1.5
    #     and countermovement 0.5 -> 1.0; suppress the whip: head_action_l2
    #     -0.15 -> -0.5, overspeed omega_max 5.0 -> 4.5, neck_action_rate
    #     -0.1 -> -0.3. Sim roll % may dip (it was 100% via the whip) - judge on
    #     dof_limit_hits_head_roll and peak omega going DOWN, then hardware.

    #
    # 9i. RETUNE 2 (10000 -> hardware transfer). The 10000 eval showed the
    #     head_roll whip fixed (247 -> 61 hits) but MIGRATED to neck_pitch/
    #     head_pitch (0/7 -> 176/185 hits, head thrown back +55/+83deg) and
    #     peak omega still 6.4 rad/s, over-rotation up to 686deg. Close the
    #     pitch hole: head_action_l2 joint_indices (7,8) -> (5,6,7,8); crank
    #     the flail tax: neck_action_rate -0.3 -> -0.5, overspeed omega_max
    #     4.5 -> 4.0. Target: peak omega ~4.5, total neck limit-hits down, and
    #     level post-roll head (+55/+83deg -> ~0). Watch over-rotation.

    #
    # 9j. RETUNE 3 (10000 -> hardware transfer). The 10000 eval showed the whip
    #     gone (neck 422 -> 63 hits) but the LEG launch still weak (countermove
    #     ~0, feet_launch 0.04). Upgrade roulade_feet_launch from velocity-based
    #     (forward omega while planted) to FORCE-based (feet ground reaction
    #     above body weight during 0-60 deg), and add
    #     scripts/probe_roulade_feet_launch.py to quantify the launch (peak force
    #     x weight, omega at 30/60 deg, peak leg speed). Resume from 9750.

    #
    # 9k. RETUNE 3b (jump launch). The probe showed the sim feet already push
    #     1.72x weight and omega@60 = 4.63, but on the real robot the feet
    #     dangle once the head plants (launch confined to 0-60 deg) and the
    #     knee-bend jump needs the CoM thrown UP. Add roulade_launch_vz:
    #     upward trunk velocity while feet planted in 0-60 deg (weight 2.0,
    #     vz_scale 0.25 m/s).

    #
    # 9l. RETUNE 4 (upside-down apex stall). Real robot gets to ~180 deg
    #     (upside down) but cannot cross the apex: it needs more angular
    #     momentum. Sim is already 100% (~350 deg), so continuing on the same
    #     rewards gives no gradient to roll faster. Relax the speed ceiling:
    #     roulade_overspeed omega_max 4.0 -> 5.0 (weight stays -0.5; neck/head
    #     whip penalties unchanged) so the policy carries more rotation through
    #     the apex. Watch omega@60 and keep dof_limit_hits_neck low.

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
                # Per-joint neck split to identify the head-flail joint.
                "neck_pitch": (5,),
                "head_pitch": (6,),
                "head_yaw": (7,),
                "head_roll": (8,),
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
        "diag/dof_limit_hits_neck_pitch": dict(
            func=microduck_mdp.roulade_diag_dof_limit_hits,
            params={"group_index": 4}, reduce="last",
        ),
        "diag/dof_limit_hits_head_pitch": dict(
            func=microduck_mdp.roulade_diag_dof_limit_hits,
            params={"group_index": 5}, reduce="last",
        ),
        "diag/dof_limit_hits_head_yaw": dict(
            func=microduck_mdp.roulade_diag_dof_limit_hits,
            params={"group_index": 6}, reduce="last",
        ),
        "diag/dof_limit_hits_head_roll": dict(
            func=microduck_mdp.roulade_diag_dof_limit_hits,
            params={"group_index": 7}, reduce="last",
        ),
        "diag/stall_rate": dict(
            func=microduck_mdp.roulade_diag_stall, reduce="last"
        ),
        "diag/split_reward": dict(
            func=microduck_mdp.roulade_diag_split_reward, reduce="last"
        ),
        "diag/pitch_track_error": dict(
            func=microduck_mdp.roulade_diag_pitch_track_error, reduce="mean"
        ),
        "diag/countermovement": dict(
            func=microduck_mdp.roulade_diag_countermovement, reduce="mean"
        ),
        "diag/feet_launch": dict(
            func=microduck_mdp.roulade_diag_feet_launch, reduce="mean"
        ),
        "diag/launch_vz": dict(
            func=microduck_mdp.roulade_diag_launch_vz, reduce="mean"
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
