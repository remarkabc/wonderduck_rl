"""Evaluate the wonderduck roulade policy from standing starts only.

Runs parallel standing-spawn episodes and reports the fraction that actually roll
OVER THE HEAD (head latch fired AND >=260deg of supported forward rotation) versus
stall head-down -- the deployability metric the TensorBoard landing terms can't give
(because mid-roll spawns inflate them).

The standing starts are a true standstill: standing-only spawns AND the élan
(forward_vel_range / standing_omega_range) is zeroed, matching the real
`robot do roulade` entry (there is no walk->roulade hand-off on the robot).
Without zeroing the élan the eval would inject momentum and report a false positive.

Usage:
    uv run python scripts/eval_roulade_standing.py <checkpoint> [--num-envs 32] [--episodes 200]

Diagnostic flag --force-head-level: once the roll completes (progress frontier
>= --force-head-level-deg), override the neck_pitch/head_pitch ACTIONS to HOME
(0 = level, per scripts/probe_head_pitch_authority.py). If "rolled AND stood up"
still holds ~100%, the residual post-roll "head down" is an under-priced habit
(raise roulade_head_pos_l2 weight). If it degrades, the forward neck is doing real
CoM/balance work (stop fighting it with reward).
"""
from __future__ import annotations

import argparse
import math
from dataclasses import asdict

import torch

import mjlab_microduck.tasks  # noqa: F401  (populate registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (
    WONDERDUCK_HOME_BASE_HEIGHT,
)

GATE_LO = math.radians(260.0)
STAND_Z = WONDERDUCK_HOME_BASE_HEIGHT
TARGET_OMEGA = 4.5
TRACK_WINDOW_LO = math.radians(10.0)
TRACK_WINDOW_HI = math.radians(300.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="path to model_N.pt")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument(
        "--force-head-level",
        action="store_true",
        help="Post-roll diagnostic: pin the neck_pitch/head_pitch actions to HOME "
        "(0) once the roll frontier reaches --force-head-level-deg, so the policy "
        "must stand with a level head. Tells habit vs balance.",
    )
    parser.add_argument(
        "--force-head-level-deg",
        type=float,
        default=260.0,
        help="Rotation frontier (deg) at which --force-head-level switches on.",
    )
    args = parser.parse_args()

    configure_torch_backends()

    env_cfg = load_env_cfg("Mjlab-Roulade-Flat-Wonderduck", play=True)
    env_cfg.scene.num_envs = env_cfg.scene.terrain.num_envs = args.num_envs
    env_cfg.auto_reset = False  # keep terminal roulade state readable after step
    # Force standing-only spawns (no reverse-curriculum mid-roll).
    env_cfg.events["set_roulade_state"].params["standing_prob"] = 1.0
    env_cfg.events["set_roulade_state"].params["midroll_prob"] = 0.0
    env_cfg.curriculum.pop("roulade_spawn_mix", None)
    # True standstill entry: zero the élan and drop its curriculum, matching the
    # real `robot do roulade` (starts from standing, no momentum hand-off).
    env_cfg.events["set_roulade_state"].params["forward_vel_range"] = (0.0, 0.0)
    env_cfg.events["set_roulade_state"].params["standing_omega_range"] = (0.0, 0.0)
    env_cfg.curriculum.pop("roulade_elan", None)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    enum = ManagerBasedRlEnv(cfg=env_cfg, device=device)

    agent_cfg = load_rl_cfg("Mjlab-Roulade-Flat-Wonderduck")
    env = RslRlVecEnvWrapper(enum, clip_actions=agent_cfg.clip_actions)

    runner_cls = load_runner_cls("Mjlab-Roulade-Flat-Wonderduck") or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

    # Head-roll joint index for the flail diagnostic (commanded vs actual).
    _hr_ids, _ = enum.scene["robot"].find_joints(r"^head_roll$")
    hr_idx = int(_hr_ids[0])

    # Neck/head joint indices for the post-roll pose readout (front/level check).
    _neck_names = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
    _neck_ids, _neck_found = enum.scene["robot"].find_joints(
        r"^(neck_pitch|head_pitch|head_yaw|head_roll)$"
    )
    _name_to_id = {n: int(i) for i, n in zip(_neck_ids, _neck_found)}
    neck_idx = [_name_to_id[n] for n in _neck_names]
    # Action columns follow the servo-joint order (wonderduck: 14 hinges, no
    # passive joints), so these joint ids are also the action indices to override.
    neck_pitch_act_idx = _name_to_id["neck_pitch"]
    head_pitch_act_idx = _name_to_id["head_pitch"]
    force_frontier = math.radians(args.force_head_level_deg)
    forced_env_steps = 0
    total_env_steps = 0

    ep_completed = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
    sat_acc = torch.zeros(args.num_envs, device=device)
    sat_cnt = torch.zeros(args.num_envs, device=device)
    pitch_err_acc = torch.zeros(args.num_envs, device=device)
    pitch_err_cnt = torch.zeros(args.num_envs, device=device)
    cm_acc = torch.zeros(args.num_envs, device=device)
    cm_cnt = torch.zeros(args.num_envs, device=device)
    hr_act_acc = torch.zeros(args.num_envs, device=device)
    hr_act_absmax = torch.zeros(args.num_envs, device=device)
    hr_tgt_absmax = torch.zeros(args.num_envs, device=device)
    hr_pos_acc = torch.zeros(args.num_envs, device=device)
    hr_pos_absmax = torch.zeros(args.num_envs, device=device)
    hr_cnt = torch.zeros(args.num_envs, device=device)
    # deg, latch, done, upright, z, min_accum_deg, peak_omega, gate_step,
    # omega_at_head, omega_decay, dof_hits(ankle,knee,hip,neck), stall, action_sat
    rows: list[tuple] = []

    while len(rows) < args.episodes:
        obs = env.get_observations()
        with torch.no_grad():
            actions = policy(obs)
        if args.force_head_level:
            # Diagnostic override: once the roll is done, force the pitch joints
            # to HOME (action 0 = delta 0 from default = level head).
            forced = env.unwrapped._roulade_max >= force_frontier
            if bool(forced.any()):
                actions = actions.clone()
                actions[forced, neck_pitch_act_idx] = 0.0
                actions[forced, head_pitch_act_idx] = 0.0
            forced_env_steps += int(forced.sum())
        total_env_steps += args.num_envs
        _obs, _rew, dones, _extras = env.step(actions)

        # head_roll flail readout: is head_roll commanded to its stop (policy) or
        # pushed there by ground contact (structural)? Compare the commanded
        # target (default + action, matching roulade_diag_action_saturation) with
        # the actual joint position.
        _hr_act = env.unwrapped.action_manager.action[:, hr_idx]
        _hr_home = env.unwrapped.scene["robot"].data.default_joint_pos[:, hr_idx]
        _hr_pos = env.unwrapped.scene["robot"].data.joint_pos[:, hr_idx]
        hr_act_acc += _hr_act
        hr_act_absmax = torch.maximum(hr_act_absmax, _hr_act.abs())
        hr_tgt_absmax = torch.maximum(hr_tgt_absmax, (_hr_home + _hr_act).abs())
        hr_pos_acc += _hr_pos
        hr_pos_absmax = torch.maximum(hr_pos_absmax, _hr_pos.abs())
        hr_cnt += 1

        # Accumulate action saturation over the episode (mean at episode end).
        sat = microduck_mdp.roulade_diag_action_saturation(env.unwrapped)
        sat_acc += sat
        sat_cnt += 1

        # Pitch-track error in the forward-roll window + countermovement value.
        accum_now, _, _ = microduck_mdp._roulade_state(env.unwrapped)
        asset_now = env.unwrapped.scene["robot"]
        omega_now = torch.nan_to_num(
            microduck_mdp._ROULADE_FWD_SIGN * asset_now.data.root_link_ang_vel_b[:, 1],
            nan=0.0,
        )
        inw = (accum_now > TRACK_WINDOW_LO) & (accum_now < TRACK_WINDOW_HI)
        err = (omega_now - TARGET_OMEGA).abs()
        if bool(inw.any()):
            pitch_err_acc[inw] += err[inw]
            pitch_err_cnt[inw] += 1
        cm_val = microduck_mdp.roulade_countermovement(env.unwrapped)
        cm_acc += cm_val
        cm_cnt += 1

        _, max_accum, _ = microduck_mdp._roulade_state(env.unwrapped)
        latch = env.unwrapped._roulade_head_latch
        ep_completed |= latch & (max_accum >= GATE_LO)

        if dones.any():
            ids = dones.nonzero(as_tuple=False).squeeze(-1)
            asset = env.unwrapped.scene["robot"]
            neck_final = asset.data.joint_pos[:, neck_idx]  # (N, 4) neck/head pose
            neck_act_final = env.unwrapped.action_manager.action[:, neck_idx]  # (N, 4)
            q = asset.data.root_link_quat_w
            upright = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)
            z = (
                asset.data.root_link_pos_w[:, 2]
                - env.unwrapped.scene.terrain.env_origins[:, 2]
            )
            min_accum = env.unwrapped._roulade_min_accum
            peak_omega = env.unwrapped._roulade_peak_omega
            gate_step = env.unwrapped._roulade_gate_step
            omega_at_head = env.unwrapped._roulade_omega_at_head
            omega_decay = env.unwrapped._roulade_omega_decay
            dof_hits = env.unwrapped._roulade_dof_hits
            stall = microduck_mdp.roulade_diag_stall(env.unwrapped)
            for i in ids.cpu().tolist():
                extra_neck = (
                    (int(dof_hits[i, 4]), int(dof_hits[i, 5]),
                     int(dof_hits[i, 6]), int(dof_hits[i, 7]))
                    if dof_hits.shape[1] >= 8 else (-1, -1, -1, -1)
                )
                rows.append(
                    (
                        math.degrees(float(max_accum[i])),
                        bool(latch[i]),
                        bool(ep_completed[i]),
                        float(upright[i]),
                        float(z[i]),
                        math.degrees(float(min_accum[i])),
                        float(peak_omega[i]),
                        int(gate_step[i]),
                        float(omega_at_head[i]),
                        float(omega_decay[i]),
                        int(dof_hits[i, 0]),
                        int(dof_hits[i, 1]),
                        int(dof_hits[i, 2]),
                        int(dof_hits[i, 3]),
                        int(stall[i]),
                        float(sat_acc[i] / max(float(sat_cnt[i]), 1.0)),
                        (
                            float(pitch_err_acc[i] / pitch_err_cnt[i])
                            if pitch_err_cnt[i] > 0
                            else -1.0
                        ),
                        float(cm_acc[i] / max(float(cm_cnt[i]), 1.0)),
                    *extra_neck,
                        float(hr_act_acc[i] / max(float(hr_cnt[i]), 1.0)),
                        float(hr_act_absmax[i]),
                        math.degrees(float(hr_tgt_absmax[i])),
                        math.degrees(float(hr_pos_acc[i] / max(float(hr_cnt[i]), 1.0))),
                        math.degrees(float(hr_pos_absmax[i])),
                        *[math.degrees(float(neck_final[i, k])) for k in range(4)],
                        *[math.degrees(float(neck_act_final[i, k])) for k in range(4)],
                    )
                )
            ep_completed[ids] = False
            sat_acc[ids] = 0.0
            sat_cnt[ids] = 0.0
            pitch_err_acc[ids] = 0.0
            pitch_err_cnt[ids] = 0.0
            cm_acc[ids] = 0.0
            cm_cnt[ids] = 0.0
            hr_act_acc[ids] = 0.0
            hr_act_absmax[ids] = 0.0
            hr_tgt_absmax[ids] = 0.0
            hr_pos_acc[ids] = 0.0
            hr_pos_absmax[ids] = 0.0
            hr_cnt[ids] = 0.0
            env.unwrapped.reset(env_ids=ids)

    step_dt = float(env.unwrapped.step_dt)
    env.close()

    n = len(rows)
    deg = [r[0] for r in rows]
    latched = sum(r[1] for r in rows)
    rolled = sum(r[2] for r in rows)
    stood = sum(1 for r in rows if r[2] and r[3] > 0.9 and r[4] > STAND_Z - 0.01)
    print(f"evaluated {n} standing-start episodes (checkpoint {args.checkpoint})")
    print(f"  head latch fired:       {latched:5d}/{n} ({100 * latched / n:5.1f}%)")
    print(f"  rolled over the head:   {rolled:5d}/{n} ({100 * rolled / n:5.1f}%)")
    print(f"  rolled AND stood up:    {stood:5d}/{n} ({100 * stood / n:5.1f}%)")
    if args.force_head_level:
        frac = forced_env_steps / max(total_env_steps, 1)
        print(
            f"  [FORCED HEAD LEVEL: frontier>={args.force_head_level_deg:.0f} deg, "
            f"active {100 * frac:.1f}% of env-steps]"
        )
    print(f"  final rotation (deg):   mean={sum(deg) / n:.0f}  max={max(deg):.0f}")
    print("  distribution:")
    for lo, hi, label in (
        (0, 120, "head-down stall"),
        (120, 260, "partial"),
        (260, 330, "rolled"),
        (330, 400, "full"),
    ):
        c = sum(1 for d in deg if lo <= d < hi)
        print(f"    {label:>16} [{lo:>3}-{hi:>3}): {c:5d} ({100 * c / n:5.1f}%)")

    # Phase telemetry (measurement only): wind-up depth (countermovement),
    # peak forward pitch rate, and steps until the roll got over the head.
    min_deg = [r[5] for r in rows]
    peak_w = [r[6] for r in rows]
    gates = [r[7] for r in rows]
    wound = sum(1 for d in min_deg if d < -5.0)
    gated = [g for g in gates if g >= 0]
    print("  countermovement (min accum):")
    print(f"    mean={sum(min_deg) / n:.0f} deg  min={min(min_deg):.0f} deg  "
          f"wound_back(<-5deg)={wound}/{n} ({100 * wound / n:5.1f}%)")
    print("  peak forward pitch rate:")
    print(f"    mean={sum(peak_w) / n:.2f} rad/s  max={max(peak_w):.2f} rad/s")
    if gated:
        mean_steps = sum(gated) / len(gated)
        print("  time to over-the-head (260 deg):")
        print(f"    mean={mean_steps:.0f} steps ({mean_steps * step_dt:.2f} s)  "
              f"min={min(gated)}  max={max(gated)}  reached={len(gated)}/{n}")
    else:
        print("  time to over-the-head (260 deg): none reached")

    # Diagnostic scalars (measurement only; mirrors Episode_Metrics/diag/*).
    oah = [r[8] for r in rows]
    dec = [r[9] for r in rows]
    valid_oah = [v for v in oah if v >= 0.0]
    nonzero_dec = [v for v in dec if abs(v) > 0.0]
    print("  diag/omega_at_head_contact:")
    if valid_oah:
        print(f"    mean={sum(valid_oah) / len(valid_oah):.2f} rad/s  "
              f"latched={len(valid_oah)}/{n}")
    else:
        print("    none latched")
    print("  diag/omega_decay_60_90:")
    print(f"    mean={sum(dec) / n:.3f} rad/s/step  nonzero={len(nonzero_dec)}/{n}")
    for gi, name in enumerate(("ankle", "knee", "hip", "neck")):
        vals = [r[10 + gi] for r in rows]
        print(f"  diag/dof_limit_hits_{name}: mean={sum(vals) / n:.1f}  max={max(vals)}")
    for gi, name in enumerate(("neck_pitch", "head_pitch", "head_yaw", "head_roll")):
        vals = [r[18 + gi] for r in rows if r[18 + gi] >= 0]
        if vals:
            print(f"  diag/dof_limit_hits_{name}: mean={sum(vals) / len(vals):.1f}  max={max(vals)}")
    hra = [r[22] for r in rows]
    hra_abs = [r[23] for r in rows]
    hrt = [r[24] for r in rows]
    hrp = [r[25] for r in rows]
    hrp_abs = [r[26] for r in rows]
    print("  head_roll flail check (limit +/-17 deg):")
    print(f"    action offset:   mean={sum(hra) / n:+.3f} rad  max|.|={max(hra_abs):.3f} rad")
    print(f"    commanded target: max|.|={max(hrt):.1f} deg")
    print(f"    actual position:  mean={sum(hrp) / n:+.1f} deg  max|.|={max(hrp_abs):.1f} deg")
    # Post-roll head pose (final step, completed episodes) — verifies the head
    # returns to FRONT (head_yaw~0) and LEVEL after the roll.
    comp = [r for r in rows if r[2]]
    if comp:
        nc = len(comp)
        labels = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
        print(f"  post-roll head pose (final step, deg; completed n={nc}):")
        for k, name in enumerate(labels):
            pos = [r[27 + k] for r in comp]
            act = [r[31 + k] for r in comp]
            print(
                f"    {name:<11s} pos mean={sum(pos) / nc:+6.1f}  "
                f"max|.|={max(abs(v) for v in pos):5.1f}   "
                f"act mean={sum(act) / nc:+7.1f}"
            )
    stalls = sum(r[14] for r in rows)
    print(f"  diag/stall_rate: {stalls}/{n} ({100 * stalls / n:5.1f}%)")
    sat = [r[15] for r in rows]
    print(f"  diag/action_saturation: mean={sum(sat) / n:.3f}  max={max(sat):.3f}")
    pe = [r[16] for r in rows if r[16] >= 0.0]
    print("  diag/pitch_track_error (in-window |ω-4.5|):")
    if pe:
        print(f"    mean={sum(pe) / len(pe):.2f} rad/s  n={len(pe)}/{n}")
    else:
        print("    none in window")
    cmv = [r[17] for r in rows]
    print(f"  diag/countermovement (B reward): mean={sum(cmv) / n:.4f}  max={max(cmv):.4f}")


if __name__ == "__main__":
    main()
