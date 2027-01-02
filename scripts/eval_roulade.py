"""Evaluate the wonderduck crown-roulade policy from standing starts.

Runs parallel standing-spawn episodes (élan zeroed = a true standstill, matching
`robot do roulade`) and prints, per episode, the crown-roulade verdict:

    crown_roulade: YES
    crown_roulade: NO — <first failing reason>

Verdict (all must hold; the reason is the first check that fails, in order):
  1. crown latch — the head-top (crown) touched the floor with the crown axis
     pointing down while the supported forward rotation was in [20°, 170°];
  2. max supported forward rotation >= 260° (rolled over);
  3. peak |omega_fwd| <= 5.5 rad/s (leg-driven, not a head-whip);
  4. upright >= 0.9 and z >= home - 0.01 (stood up);
  5. head recentered (all four neck joints within ~25° of HOME).

Usage:
    uv run python scripts/eval_roulade.py <checkpoint> [--num-envs 32] [--episodes 200]
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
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
CROWN_WINDOW_LO = math.radians(20.0)
CROWN_WINDOW_HI = math.radians(170.0)
STAND_Z = WONDERDUCK_HOME_BASE_HEIGHT
PEAK_OMEGA_MAX = 5.5
UPRIGHT_MIN = 0.9
Z_TOL = 0.01
# Post-roll "head recentered" tolerance from 0° per neck joint. 45° admits the
# legitimate ~+18° head_pitch forward brace (HOME head_pitch is 20° -> ~38°,
# which helps stand-up) while still flagging a genuinely thrown-back head
# (dev's +55/+83° failure). 25° was too strict (only 1.4° above HOME).
HEAD_LEVEL_MAX_DEG = 45.0
_NECK_NAMES = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")


def _verdict(row: dict) -> tuple[bool, str]:
    """Return (is_crown_roulade, reason). First failing check in priority order."""
    if not row["latch"]:
        if not row["head_touched"]:
            return False, "no crown contact (never touched head)"
        if not row["crown_down"]:
            return False, "no crown contact (touched but crown not down)"
        return False, "no crown contact (crown-down outside window)"
    if row["accum_deg"] < math.degrees(GATE_LO):
        return False, "did not roll over (stall / shoulder / ballistic)"
    if row["peak_omega"] > PEAK_OMEGA_MAX:
        return False, "head-whip"
    if row["upright"] < UPRIGHT_MIN or row["z"] < STAND_Z - Z_TOL:
        return False, "crumpled (no stand-up)"
    if not row["head_level"]:
        return False, "head not recentered"
    return True, ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="path to model_N.pt")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument(
        "--max-print", type=int, default=200,
        help="max per-episode verdict lines to print (0 = none)",
    )
    args = parser.parse_args()

    configure_torch_backends()

    env_cfg = load_env_cfg("Mjlab-Roulade-Flat-Wonderduck", play=True)
    env_cfg.scene.num_envs = env_cfg.scene.terrain.num_envs = args.num_envs
    env_cfg.auto_reset = False  # keep terminal roulade state readable after step
    # Standing-only spawns; zero the élan (= true standstill entry).
    reset_params = env_cfg.events["set_roulade_state"].params
    reset_params["standing_prob"] = 1.0
    reset_params["midroll_prob"] = 0.0
    reset_params["forward_vel_range"] = (0.0, 0.0)
    reset_params["standing_omega_range"] = (0.0, 0.0)
    env_cfg.curriculum.pop("roulade_spawn_mix", None)
    env_cfg.curriculum.pop("roulade_elan", None)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    enum = ManagerBasedRlEnv(cfg=env_cfg, device=device)

    agent_cfg = load_rl_cfg("Mjlab-Roulade-Flat-Wonderduck")
    env = RslRlVecEnvWrapper(enum, clip_actions=agent_cfg.clip_actions)

    runner_cls = load_runner_cls("Mjlab-Roulade-Flat-Wonderduck") or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

    robot = enum.scene["robot"]
    head_sensor = enum.scene.sensors["head_ground_contact"]
    # Neck/head joint indices for the post-roll head-level readout.
    _neck_ids, _neck_names = robot.find_joints(
        r"^(neck_pitch|head_pitch|head_yaw|head_roll)$"
    )
    _name_to_id = {n: int(i) for i, n in zip(_neck_ids, _neck_names)}
    neck_idx = [_name_to_id[n] for n in _NECK_NAMES]

    # Per-env episode-scoped accumulators (for the verdict + its sub-reason).
    ep_latch = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
    rolled_ep = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
    head_touched = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
    crown_down = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
    launch_acc = torch.zeros(args.num_envs, device=device)
    speed_acc = torch.zeros(args.num_envs, device=device)
    step_cnt = torch.zeros(args.num_envs, device=device)
    rows: list[dict] = []

    while len(rows) < args.episodes:
        obs = env.get_observations()
        with torch.no_grad():
            actions = policy(obs)
        _obs, _rew, dones, _extras = env.step(actions)

        # --- per-step crown-contact tracking (for the verdict sub-reason) ----
        found = head_sensor.data.found
        hc = (found.view(found.shape[0], -1) > 0).any(dim=-1)
        crown_now = microduck_mdp._head_top_down(enum, robot)
        head_touched |= hc
        crown_down |= hc & crown_now
        launch_acc += microduck_mdp.roulade_launch(enum)
        speed_acc += microduck_mdp.roulade_tumble_speed(enum)
        step_cnt += 1

        latch_now = enum._roulade_head_latch
        _, max_accum_now, _ = microduck_mdp._roulade_state(enum)
        ep_latch |= latch_now
        rolled_ep |= latch_now & (max_accum_now >= GATE_LO)

        if dones.any():
            ids = dones.nonzero(as_tuple=False).squeeze(-1)
            neck_final = robot.data.joint_pos[:, neck_idx]
            q = robot.data.root_link_quat_w
            upright = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)
            z = robot.data.root_link_pos_w[:, 2] - enum.scene.terrain.env_origins[:, 2]
            dof_hits = enum._roulade_dof_hits
            min_accum = enum._roulade_min_accum
            peak_omega = enum._roulade_peak_abs_omega
            stall = microduck_mdp.roulade_diag_stall(enum)
            for i in ids.cpu().tolist():
                neck_deg = [math.degrees(float(neck_final[i, k])) for k in range(4)]
                rows.append(
                    {
                        "accum_deg": math.degrees(float(max_accum_now[i])),
                        "latch": bool(ep_latch[i]),
                        "head_touched": bool(head_touched[i]),
                        "crown_down": bool(crown_down[i]),
                        "rollover": bool(rolled_ep[i]),
                        "upright": float(upright[i]),
                        "z": float(z[i]),
                        "min_accum_deg": math.degrees(float(min_accum[i])),
                        "peak_omega": float(peak_omega[i]),
                        "neck_hits": [int(dof_hits[i, k]) for k in range(4)],
                        "stall": int(stall[i]),
                        "launch": float(launch_acc[i] / max(float(step_cnt[i]), 1.0)),
                        "tumble_speed": float(speed_acc[i] / max(float(step_cnt[i]), 1.0)),
                        "neck_deg": neck_deg,
                        "head_level": all(abs(d) <= HEAD_LEVEL_MAX_DEG for d in neck_deg),
                    }
                )
            ep_latch[ids] = False
            rolled_ep[ids] = False
            head_touched[ids] = False
            crown_down[ids] = False
            launch_acc[ids] = 0.0
            speed_acc[ids] = 0.0
            step_cnt[ids] = 0.0
            enum.reset(env_ids=ids)

    env.close()

    n = len(rows)
    verdicts = [_verdict(r) for r in rows]
    crown_yes = sum(1 for ok, _ in verdicts if ok)
    latched = sum(r["latch"] for r in rows)
    rolled = sum(r["rollover"] for r in rows)
    stood = sum(
        1 for r in rows
        if r["rollover"] and r["upright"] >= UPRIGHT_MIN and r["z"] >= STAND_Z - Z_TOL
    )

    print(f"evaluated {n} standing-start episodes (checkpoint {args.checkpoint})")
    print(f"  head latch fired:        {latched:5d}/{n} ({100 * latched / n:5.1f}%)")
    print(f"  rolled over the head:    {rolled:5d}/{n} ({100 * rolled / n:5.1f}%)")
    print(f"  rolled AND stood up:     {stood:5d}/{n} ({100 * stood / n:5.1f}%)")
    print(f"  CROWN_ROULADE (verdict): {crown_yes:5d}/{n} ({100 * crown_yes / n:5.1f}%)")

    print("  crown_roulade failure reasons:")
    for reason, cnt in Counter(r or "YES" for _, r in verdicts).most_common():
        label = "crown_roulade YES" if reason == "YES" else reason
        print(f"    {label:50s} {cnt:5d} ({100 * cnt / n:5.1f}%)")

    print("  final rotation distribution:")
    for lo, hi, label in (
        (0, 120, "head-down stall"),
        (120, 260, "partial"),
        (260, 330, "rolled"),
        (330, 400, "full"),
    ):
        cnt = sum(1 for r in rows if lo <= r["accum_deg"] < hi)
        print(f"    {label:>16} [{lo:>3}-{hi:>3}): {cnt:5d} ({100 * cnt / n:5.1f}%)")

    # Diagnostic scalars (mirror Episode_Metrics/diag/*).
    peak = [r["peak_omega"] for r in rows]
    print(f"  diag/omega_peak:         mean={sum(peak) / n:.2f} rad/s  max={max(peak):.2f}")
    launch = [r["launch"] for r in rows]
    print(f"  diag/launch:             mean={sum(launch) / n:.4f}  max={max(launch):.4f}")
    speed = [r["tumble_speed"] for r in rows]
    print(f"  diag/tumble_speed:       mean={sum(speed) / n:.4f}")
    stall = sum(r["stall"] for r in rows)
    print(f"  diag/stall:              {stall}/{n} ({100 * stall / n:5.1f}%)")
    for gi, name in enumerate(_NECK_NAMES):
        vals = [r["neck_hits"][gi] for r in rows]
        print(f"  diag/dof_limit_hits_{name}: mean={sum(vals) / n:.1f}  max={max(vals)}")
    min_deg = [r["min_accum_deg"] for r in rows]
    print(
        f"  countermovement (min accum): mean={sum(min_deg) / n:.0f} deg  "
        f"min={min(min_deg):.0f} deg"
    )
    # Post-roll head angle per neck joint (deg from 0; Wonderduck HOME is
    # neck_pitch 23.6°, head_pitch 20°). The recenter verdict wants all 4
    # within HEAD_LEVEL_MAX_DEG, so this shows how far off (and which joint).
    for gi, name in enumerate(_NECK_NAMES):
        vals = [abs(r["neck_deg"][gi]) for r in rows]
        print(
            f"  post-roll |{name}|: mean={sum(vals) / n:5.1f} deg  "
            f"max={max(vals):5.1f} deg"
        )
    head_lvl = sum(1 for r in rows if r["head_level"])
    print(
        f"  head_level (all 4 <= {HEAD_LEVEL_MAX_DEG:.0f}°): {head_lvl}/{n} "
        f"({100 * head_lvl / n:5.1f}%)"
    )

    # Per-episode verdict lines.
    if args.max_print > 0:
        print(f"  per-episode verdicts (first {min(args.max_print, n)}):")
        for idx, (r, (ok, reason)) in enumerate(zip(rows, verdicts)):
            if idx >= args.max_print:
                break
            tag = "YES" if ok else f"NO - {reason}"
            hit = ",".join(str(v) for v in r["neck_hits"])
            nd = ",".join(f"{v:.0f}" for v in r["neck_deg"])
            lvl = "Y" if r["head_level"] else "N"
            print(
                f"    ep {idx:03d} latch={'Y' if r['latch'] else 'N'} "
                f"accum={r['accum_deg']:5.0f}deg peak_w={r['peak_omega']:4.2f} "
                f"neck_hits=[{hit}] neck_deg=[{nd}] upright={r['upright']:.2f} "
                f"z={r['z']:.3f} head_level={lvl} -> crown_roulade: {tag}"
            )


if __name__ == "__main__":
    main()
