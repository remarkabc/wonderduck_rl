"""Forward-roll (roulade) recipe on the wonderduck robot.

Ported from the official MicroDuck roulade task (``microduck_roulade_env_cfg``:
episodic policy — stand, roll forward over the flat top of the head, land back
on the feet).  The reward set, gates, curriculum and PPO recipe are kept
unchanged; what changes is the robot layer and every quantity measured off the
microduck model (see the list below).  Read the MicroDuck module docstring and
the roulade section of ``tasks/mdp.py`` for the run-1..5 lesson arc behind the
reward design.

WonderDuck adaptations
----------------------
• Robot / contacts — ``WONDERDUCK_CONTACT_ROBOT_CFG`` ("ground" collision
  profile), the profile the runtime selects for the roulade slot
  (``wonderduck/robot/contact_profiles.py``: role ``roulade`` → ``ground``).
• Actuator — the calibrated HX-08LCM ``wonderduck.json`` fit with the official
  3–6-step delay group (``configure_calibration(..., "official")``), the same
  hardware layer as the standup / sitstand / velstand recipes.
• Heights — the standing trunk height is the shared model home height
  ``WONDERDUCK_HOME_BASE_HEIGHT`` = 0.111848 m (vs 0.115 m on MicroDuck).
  Every metric height constant is rebased from it: landing targets, height
  gates, the arrival damper band, rise-velocity ceiling, and the reverse
  curriculum spawn heights (the mid-roll band is scaled with the model height).
• Head latch — the roulade only counts a roll when the FLAT HEAD TOP touches
  the floor (run-5 fix).  MicroDuck's head shell body is ``jaw_soft``; the
  wonderduck body that carries the head ground collision geoms
  (``head_roll_ground_collision`` / ``head_bottom_ground_collision``) is
  ``head_roll``.  Its local top axis, world-up expressed in ``head_roll`` at
  HOME, is (0.061321, 0.0, 0.998118) — measured from the shared MJCF (body
  chain × scene.xml "home" keyframe).  With that axis and a trunk pitched
  110°, HOME reads dot(-z) = +0.284 (no latch) and the chin tuck reads +0.712
  (latch) — the same separation as MicroDuck's measured +0.6 / −0.99.
• Chin tuck — the wonderduck MJCF swaps the *body* names head_pitch /
  neck_pitch relative to their *joint* names, but the joint names are intact.
  The microduck pair (neck_pitch −1.0, head_pitch +1.0) puts the head-top
  direction at (0.909, 0, −0.416) in the trunk frame on BOTH models, so the
  tuck chin values are kept as-is.
• Knee tuck — MicroDuck knees stop at ±90° and its tucked spawn uses 1.25 rad
  (71.6°).  WonderDuck knees stop at −70°..74°: 1.25 rad sits only 2.4° from
  the hard stop and 4.8° beyond the 0.9 soft limit, so the tucked spawn is
  reduced to 1.10 rad (63°) — inside the soft limit.  The physical pose itself
  is reachable (bench-verified in the Studio action editor); the policy keeps
  the whole soft range for its own tuck.
• Servo layout — both models have the same 14 joints in the same order
  (0–4 left leg, 5–8 neck/head, 9–13 right leg; wonderduck has no mouth joint),
  so the shared ``TUCK_OVERRIDES`` indices, ``joint_indices`` lists and the
  61-D observation / 14-D action contract carry over unchanged.
• Crown gate (v3) — the wonderduck head is a long pod whose flat face plate is
  the lowest part whenever the head is pitched less than ~100°.  Measured on
  the shared collision meshes (head_roll frame, world pitch φ): φ 50–90° the
  face plate carries the head at a support radius of 0.065 m; φ 105–180° the
  flat crown carries it at 0.086 m; the transition is a ~2.1 cm step over the
  face's top edge.  A standing start that leans in with a neutral neck lands
  face-first at φ ≈ 85–95°, hits that step and parks there — the 2000-iter run
  did exactly this ("marching on the mouth"), banking ~95° of progress for
  free.  v3 makes the crown the only thing that pays in the head phase:
  * in the face-down sector (head not tucked yet, face normal pointing at the
    floor — φ < ~107°), forward rotation is scaled by the head-top factor
    (0 = face down, 1 = flat top down) once the accumulator passes 40°, and
    unconditionally while the face plate touches the floor: a face-plant
    banks at most the first 40° of the lean instead of ~95° for free;
  * ``roulade_head_pivot`` is replaced by a crown-only version (no 30 %
    baseline for face contact) and slightly up-weighted;
  * ``roulade_face_plant_penalty`` penalises head contact while the face
    plate is the lowest part;
  * the mid-roll spawn tuck factor starts at 0.6 (not 0.3) so no reverse-
    curriculum spawn starts face-planted.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from typing import Any

import torch

from mjlab.managers import RewardTermCfg
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_roulade_env_cfg import (
    MicroduckRouladeRlCfg,
    make_microduck_roulade_env_cfg,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG
from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration
from mjlab_microduck.wonderduck.robot.resources import require_current_calibration
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (
    WONDERDUCK_CONTACT_ROBOT_CFG,
    WONDERDUCK_HOME_BASE_HEIGHT,
)
from mjlab_microduck.tasks.mdp import randomize_bam_friction
from .geometry import HEAD_BODY_NAMES, adapt_robot_geometry


# Standing trunk height measured from the shared wonderduck model (scene "home"
# keyframe), replacing MicroDuck's empirically measured 0.115 m.
STAND_Z = WONDERDUCK_HOME_BASE_HEIGHT
_MICRODUCK_STAND_Z = 0.115
_HEIGHT_SCALE = STAND_Z / _MICRODUCK_STAND_Z

# Canonical 14-servo joint order of the shared MJCF (identical on both
# models; used only to validate the tuck anchor against the joint stops).
SERVO_JOINTS = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)

# WonderDuck head-latch geometry: the body carrying the head's ground-collision
# geoms, and world-up expressed in that body's local frame at HOME.
ROULADE_HEAD_BODY = "head_roll"
ROULADE_HEAD_TOP_AXIS = (0.061321, 0.0, 0.998118)
_MICRODUCK_HEAD_BODY = "jaw_soft"

# Tucked spawn anchor, keyed by the canonical servo index.  Only the knees
# differ from MicroDuck (1.25 rad there, −70°..74° stops here → 1.10 rad);
# see the module docstring for the reachability note.
TUCK_OVERRIDES = {
    2: -1.15,   # left  hip_pitch
    3: 1.10,    # left  knee
    4: 1.05,    # left  ankle
    5: -1.0,    # neck_pitch  (chin tuck)
    6: 1.0,     # head_pitch  (chin tuck)
    11: 1.15,   # right hip_pitch
    12: -1.10,  # right knee
    13: -1.05,  # right ankle
}

# Standing spawn: the same ±5 mm band the other wonderduck recipes reset to.
STANDING_Z_MIN = STAND_Z - 0.005
STANDING_Z_MAX = STAND_Z + 0.005
# Mid-roll spawn: MicroDuck's 0.05–0.10 m band over its 0.115 m stand height,
# scaled with the wonderduck stand height (≈ 0.0486–0.0973 m).
MIDROLL_Z_MIN = 0.05 * _HEIGHT_SCALE
MIDROLL_Z_MAX = 0.10 * _HEIGHT_SCALE

# Crown gate: from this accumulator angle onward, forward rotation in the
# face-down sector only pays once the head is tucked (head top factor).  A
# tucked anchor reaches the crown at φ = accum + 114.6°, so it passes at once;
# an untucked lean is in the face plate sector (φ = accum − 3.5°) and stops
# earning at 40° instead of banking the full ~95° lean for free.
CROWN_GATE_START = math.radians(40.0)


def _head_top_axis_world_z(env, asset):
    """World-z component of the head-top axis (model-aware, cached per env).

    Also caches ``env._roulade_head_is_wonderduck`` so the crown gate can tell
    a WonderDuck model (``head_roll`` body) from an upstream MicroDuck model
    (``jaw_soft`` body) without another lookup.
    """
    model = getattr(env, "_roulade_head_model", None)
    if model is None:
        ids, _ = asset.find_bodies(f"^{ROULADE_HEAD_BODY}$")
        is_wonderduck = len(ids) == 1
        if is_wonderduck:
            model = (ids[0], ROULADE_HEAD_TOP_AXIS)
        else:
            ids, _ = asset.find_bodies(f"^{_MICRODUCK_HEAD_BODY}$")
            if len(ids) != 1:
                raise ValueError(
                    "roulade head latch: model has neither the wonderduck "
                    f"{ROULADE_HEAD_BODY!r} body nor the MicroDuck {_MICRODUCK_HEAD_BODY!r} body"
                )
            model = (ids[0], tuple(microduck_mdp._HEAD_TOP_AXIS))
        env._roulade_head_model = model
        env._roulade_head_is_wonderduck = is_wonderduck
    body_id, axis = model
    q = asset.data.body_link_quat_w[:, body_id]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    a, b, c = axis
    # z-component of R(q) @ axis_local
    return (
        2.0 * (x * z - w * y) * a
        + 2.0 * (y * z + w * x) * b
        + (1.0 - 2.0 * (x * x + y * y)) * c
    )


def wonderduck_head_top_down(env, asset):
    """True where the wonderduck head-top axis points at the floor.

    Drop-in replacement for ``mjlab_microduck.tasks.mdp._head_top_down``.  The
    shared roulade reward functions look the symbol up on the mdp module at
    call time, so installing this function routes the latch for every roulade
    task.  The check is model-aware: a model with a ``head_roll`` body uses the
    wonderduck body/axis, a MicroDuck model (``jaw_soft``) keeps the official
    latch — both roulade tasks stay correct in the same process.
    """
    return _head_top_axis_world_z(env, asset) < -microduck_mdp._HEAD_TOP_DOWN_MIN


def head_top_factor(env, asset):
    """0 when the head top is not pointing down yet, 1 once it is.

    Smooth ramp on the same axis/threshold as the latch: at the wonderduck
    face plant (head pitched ≈ 86–95°) the axis points sideways → 0; by
    φ ≈ 107° (flat crown on the floor) it reaches 1.
    """
    z = _head_top_axis_world_z(env, asset)
    return torch.clamp(-z / microduck_mdp._HEAD_TOP_DOWN_MIN, 0.0, 1.0)


def _head_face_axis_world_z(env, asset):
    """World-z of the head body's local +x (face normal), model-aware."""
    _head_top_axis_world_z(env, asset)  # populate the cached model
    body_id, _ = env._roulade_head_model
    q = asset.data.body_link_quat_w[:, body_id]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return 2.0 * (x * z - w * y)


def head_face_zone(env, asset):
    """True while the head is pitched onto its face plate (φ ∈ (0°, 107°)).

    ``top_z > −0.3`` excludes the crown/back phase (top pointing down) and
    ``face_z < 0`` excludes the post-crown back-of-head contact (φ > 180°,
    where the face normal points up): only the face-down sector is flagged,
    so legitimate crown/nape rolling is never touched.
    """
    top_z = _head_top_axis_world_z(env, asset)
    face_z = _head_face_axis_world_z(env, asset)
    return (top_z > -microduck_mdp._HEAD_TOP_DOWN_MIN) & (face_z < 0.0)


def wonderduck_update_roulade_accum(env, asset):
    """``mdp._update_roulade_accum`` + the wonderduck crown gate (v3).

    Identical to the shared update (support gate, sagittal flatness gate,
    step guard, head latch) with one wonderduck-only factor: forward
    rotation in the face-down sector (head not tucked yet, face normal
    pointing at the floor) is scaled by ``head_top_factor`` once the
    accumulator passes ``CROWN_GATE_START`` — and always while the head is
    touching the floor face-down.  A face-plant therefore banks at most the
    first 40° of the lean; a tucked, crown-first roll keeps full credit, and
    the later back-of-head / nape contact (φ > 180°) is never gated.
    MicroDuck models are left untouched (flag False), so the upstream roulade
    task keeps its exact behaviour in the same process.
    """
    mdp = microduck_mdp
    mdp._roulade_state(env)
    step = int(env.common_step_counter)
    if step != env._roulade_last_update_step:
        omega_fwd = mdp._ROULADE_FWD_SIGN * asset.data.root_link_ang_vel_b[:, 1]
        delta = torch.nan_to_num(omega_fwd, nan=0.0) * env.step_dt
        supported = mdp._sensor_any_contact(env, mdp._ROULADE_SUPPORT_SENSOR)
        if supported is not None:
            delta = delta * supported.float()
        # Sagittal flatness gate (run-5): side/shoulder rolls don't count.
        y_z = torch.nan_to_num(mdp._lateral_axis_z(asset.data.root_link_quat_w), nan=1.0).abs()
        t = torch.clamp((mdp._FLAT_ZERO - y_z) / (mdp._FLAT_ZERO - mdp._FLAT_FULL), 0.0, 1.0)
        delta = delta * (t * t * (3.0 - 2.0 * t))

        head_contact = mdp._sensor_any_contact(env, mdp._ROULADE_HEAD_SENSOR)
        if head_contact is not None:
            top_down = mdp._head_top_down(env, asset)  # also caches the model flags
            if getattr(env, "_roulade_head_is_wonderduck", False):
                # Crown gate: in the face-down sector, progress only pays
                # once the head is tucked — from 40° of lean onward, and
                # unconditionally while the face plate is on the floor.
                in_face_sector = head_face_zone(env, asset)
                gated = in_face_sector & (
                    (env._roulade_accum > CROWN_GATE_START) | head_contact
                )
                factor = head_top_factor(env, asset)
                delta = torch.where(gated, delta * factor, delta)
        env._roulade_accum = env._roulade_accum + delta
        env._roulade_max = torch.maximum(env._roulade_max, env._roulade_accum)

        if head_contact is not None:
            in_window = (env._roulade_accum > mdp._HEAD_LATCH_LO) & (
                env._roulade_accum < mdp._HEAD_LATCH_HI
            )
            env._roulade_head_latch = env._roulade_head_latch | (
                head_contact & in_window & top_down
            )
        env._roulade_last_update_step = step


def wonderduck_roulade_head_pivot(
    env,
    sensor_name: str = "head_ground_contact",
    angle_lo: float = math.radians(30.0),
    angle_hi: float = math.radians(240.0),
    rate_norm: float = 2.0,
    asset_cfg=microduck_mdp._DEFAULT_ASSET_CFG,
):
    """Crown-only head-pivot shaping (v3) — the strict twin of the shared term.

    ``contact × window × rate × head_top_factor`` (instead of the shared
    ``0.3 + 0.7·top_down``): face/side contact pays nothing, so the dense
    shaping only rewards pivoting over the flat top of the head.
    """
    asset = env.scene[asset_cfg.name]
    microduck_mdp._update_roulade_accum(env, asset)
    accum, _, _ = microduck_mdp._roulade_state(env)

    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    found = env.scene.sensors[sensor_name].data.found
    contact = (found.view(found.shape[0], -1) > 0).any(dim=-1).float()

    in_window = ((accum > angle_lo) & (accum < angle_hi)).float()
    omega_fwd = microduck_mdp._ROULADE_FWD_SIGN * asset.data.root_link_ang_vel_b[:, 1]
    rate = torch.clamp(torch.nan_to_num(omega_fwd, nan=0.0) / rate_norm, 0.0, 1.0)
    return contact * in_window * rate * head_top_factor(env, asset)


def wonderduck_face_plant_penalty(
    env,
    sensor_name: str = "head_ground_contact",
    asset_cfg=microduck_mdp._DEFAULT_ASSET_CFG,
):
    """Positive signal while the head rests on its face plate (v3).

    ``contact × face_zone × (1 − head_top_factor)``: flagged only in the
    face-down sector (top axis not down yet and face normal pointing at the
    floor, φ < ~107°), so it pushes the policy off the flat face plate without
    taxing crown/nape rolling or the post-roll recovery, where the neck and
    back legitimately touch the ground.  Use with a negative weight.
    """
    asset = env.scene[asset_cfg.name]
    microduck_mdp._update_roulade_accum(env, asset)

    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    found = env.scene.sensors[sensor_name].data.found
    contact = (found.view(found.shape[0], -1) > 0).any(dim=-1).float()
    zone = head_face_zone(env, asset).float()
    return contact * zone * (1.0 - head_top_factor(env, asset))


# Installed at import (the wonderduck task package is the registration entry
# point).  Idempotent: re-assigning the same functions is harmless.
microduck_mdp._head_top_down = wonderduck_head_top_down
microduck_mdp._update_roulade_accum = wonderduck_update_roulade_accum


@dataclass
class RouladePpoCfg(PpoWithSymmetryCfg):
    """Keep the symmetry dictionary compatible with native CLI help."""

    symmetry_cfg: dict[str, Any] | None = None


def _validate_tuck_anchor(robot) -> None:
    """Require the tucked spawn to sit inside the wonderduck soft limits."""
    names = list(robot.init_state.joint_pos)
    if tuple(names) != SERVO_JOINTS:
        raise ValueError("Roulade tuck indices require the canonical 14-servo joint order")
    spec = robot.spec_fn()
    factor = robot.articulation.soft_joint_pos_limit_factor
    for index, angle in TUCK_OVERRIDES.items():
        name = SERVO_JOINTS[index]
        lower, upper = spec.joint(name).range
        middle = (lower + upper) / 2
        half = (upper - lower) / 2 * factor
        if not middle - half <= angle <= middle + half:
            raise ValueError(
                f"Tuck angle {angle:+.3f} rad for {name} lies outside the wonderduck "
                f"soft limit [{middle - half:+.3f}, {middle + half:+.3f}]"
            )


def make_roulade_config(*, play=False):
    """Create the wonderduck forward-roll environment and PPO config."""
    env = deepcopy(make_microduck_roulade_env_cfg(play=play))
    adapt_robot_geometry(env, WONDERDUCK_CONTACT_ROBOT_CFG)
    configure_calibration(env, require_current_calibration(), "official")

    env.scene.num_envs = env.scene.terrain.num_envs = 1 if play else 4096

    # Sensors: the shared recipe targets MicroDuck's jaw_soft head body for the
    # head-ground contact; retarget it at the wonderduck head bodies.
    env.scene.sensors = tuple(
        replace(sensor, primary=replace(sensor.primary, pattern=f"^({'|'.join(HEAD_BODY_NAMES)})$"))
        if sensor.name == "head_ground_contact" else sensor
        for sensor in env.scene.sensors
    )

    # Observation noise shared with the other wonderduck recipes.
    for group, name, amplitude in (
        ("actor", "base_ang_vel", .06),
        ("actor", "projected_gravity", .03),
        ("actor", "joint_pos", .01),
        ("critic", "joint_pos", .01),
    ):
        term = env.observations[group].terms[name]
        term.noise = replace(term.noise, n_min=-amplitude, n_max=amplitude)

    # NaN hardening shared with the wonderduck standup recipe: a non-finite
    # foot contact force slips past the state-only NaN guard, and a roll puts
    # far more degenerate contacts on the floor than the MicroDuck recipe saw.
    for name, safe in (
        ("foot_contact_forces", microduck_mdp.foot_contact_forces_safe),
        ("foot_air_time", microduck_mdp.foot_air_time_safe),
    ):
        if name in env.observations["critic"].terms:
            env.observations["critic"].terms[name].func = safe
    nan_terminal = env.terminations["nan_state"]
    nan_params = getattr(nan_terminal, "params", None) or {}
    nan_terminal.params = {**nan_params, "sensor_names": ("feet_ground_contact",)}

    # Domain randomisation shared with the other wonderduck recipes.
    env.events["foot_friction"].params["ranges"] = (.4, 1.5)
    env.events["randomize_joint_friction"].func = randomize_bam_friction

    # Heights: rebase every metric height constant from MicroDuck's 0.115 m
    # standing height to the shared wonderduck home height.
    for name in (
        "roulade_landing_composite",
        "roulade_height_after_roll",
        "roulade_landing_sharp",
        "roulade_stand_tax",
    ):
        env.rewards[name].params["target_height"] = STAND_Z
    env.rewards["roulade_rise_velocity"].params["max_height"] = STAND_Z + .01
    arrival = env.rewards["arrival_damping"].params
    arrival["height_low"] = STAND_Z - .025
    arrival["height_high"] = STAND_Z - .005

    # Reverse-curriculum spawns: wonderduck heights, the wonderduck tuck and a
    # tuck factor that never spawns the head face-planted.  φ = pitch − 3.5° +
    # 118.1°·u; with u ≥ 0.6 even the 50° spawn starts at φ ≈ 117° (crown).
    _validate_tuck_anchor(env.scene.entities["robot"])
    env.events["set_roulade_state"].params.update(
        standing_z_min=STANDING_Z_MIN,
        standing_z_max=STANDING_Z_MAX,
        midroll_z_min=MIDROLL_Z_MIN,
        midroll_z_max=MIDROLL_Z_MAX,
        tuck_overrides=TUCK_OVERRIDES,
        tuck_factor_range=(0.6, 1.0),
    )

    # v3 crown-first gating (see module docstring): the flat face plate is a
    # dead end — once the head touches down off its crown, no progress is
    # banked, the pivot shaping is zeroed and a small face-plant penalty bites.
    env.rewards["roulade_head_pivot"].func = wonderduck_roulade_head_pivot
    env.rewards["roulade_head_pivot"].weight = 0.75
    env.rewards["roulade_face_plant_penalty"] = RewardTermCfg(
        func=wonderduck_face_plant_penalty,
        weight=-0.2,
        params={"sensor_name": "head_ground_contact"},
    )

    # Discovery window: the inherited MicroDuck curriculum tightens two things
    # at iteration 1500 (step 36000) — com_range 0.01 → 0.015 and
    # action_rate_weight −0.1 → −0.2.  On the wonderduck that stage coincided
    # with the policy losing its dynamic feet-off-ground attempt and sliding
    # into a static head-press basin: raw action change fell ~40 % over the
    # next 300 iterations, head_pivot halved and dof_pos_limits worsened.
    # Push every attempt-tax introduction later (spawn-mix stages unchanged)
    # so the roll has room to be discovered.
    env.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": -0.1},
        {"step": 3500 * 24, "weight": -0.2},
        {"step": 5000 * 24, "weight": -0.4},
    ]
    env.curriculum["com_range"].params["range_stages"] = [
        {"step": 0, "range": 0.003},
        {"step": 500 * 24, "range": 0.005},
        {"step": 1000 * 24, "range": 0.01},
        {"step": 4000 * 24, "range": 0.015},
    ]
    env.curriculum["arrival_damping_weight"].params["weight_stages"] = [
        {"step": 0, "weight": 0.0},
        {"step": 4000 * 24, "weight": -0.025},
        {"step": 5000 * 24, "weight": -0.05},
    ]
    env.curriculum["torque_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": 0.0},
        {"step": 4000 * 24, "weight": -5e-4},
        {"step": 5000 * 24, "weight": -1e-3},
    ]
    env.curriculum["gentle_landing_weight"].params["weight_stages"] = [
        {"step": 0, "weight": 0.002},
        {"step": 4000 * 24, "weight": 0.005},
    ]

    agent = deepcopy(MicroduckRouladeRlCfg)
    agent.algorithm = RouladePpoCfg(**{
        item.name: getattr(agent.algorithm, item.name)
        for item in fields(agent.algorithm)
    })
    agent.algorithm.symmetry_cfg = deepcopy(SYMMETRY_CFG)
    agent.seed = 42
    agent.max_iterations = 10_000
    agent.save_interval = 250
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.resume = False
    agent.load_run = agent.load_checkpoint = ""
    agent.experiment_name = "wonderduck_roulade"
    agent.run_name = "roulade"
    env.seed = 42
    return env, agent
