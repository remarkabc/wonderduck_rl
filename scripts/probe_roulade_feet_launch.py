"""Probe the roulade leg-launch (feet momentum) from standing starts in sim.

Measures the launch phase (0-60 deg of supported forward rotation) that the
aggregate TensorBoard / eval-script numbers hide:
  - peak foot ground-reaction force (x body weight)
  - forward pitch rate omega at 30 deg and 60 deg
  - peak leg (hip/knee/ankle) joint speed
  - time to reach 60 deg, and whether the roll completed (head latch + 260 deg)

Usage:
    uv run python scripts/probe_roulade_feet_launch.py <checkpoint> \
        [--num-envs 32] [--episodes 64]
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

GATE_LO = math.radians(260.0)
LAUNCH_HI = math.radians(60.0)
ANGLE_30 = math.radians(30.0)
GRAVITY = 9.81


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="path to model_N.pt")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=64)
    args = parser.parse_args()

    configure_torch_backends()

    env_cfg = load_env_cfg("Mjlab-Roulade-Flat-Wonderduck", play=True)
    env_cfg.scene.num_envs = env_cfg.scene.terrain.num_envs = args.num_envs
    env_cfg.auto_reset = False
    env_cfg.events["set_roulade_state"].params["standing_prob"] = 1.0
    env_cfg.events["set_roulade_state"].params["midroll_prob"] = 0.0
    env_cfg.curriculum.pop("roulade_spawn_mix", None)
    # True standstill entry (matches the real `robot do roulade`).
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

    asset = enum.scene["robot"]
    servo_ids = microduck_mdp._servo_joint_ids(enum, asset)
    # Leg servos (canonical): ankle=(4,13) knee=(3,12) hip=(0,1,2,9,10,11)
    leg_joint_ids = [servo_ids[i] for i in (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)]

    n = args.num_envs
    peak_force = torch.zeros(n, device=device)
    peak_leg_speed = torch.zeros(n, device=device)
    peak_vz = torch.zeros(n, device=device)
    omega_30 = torch.full((n,), float("nan"), device=device)
    omega_60 = torch.full((n,), float("nan"), device=device)
    step_30 = torch.full((n,), -1, dtype=torch.long, device=device)
    step_60 = torch.full((n,), -1, dtype=torch.long, device=device)
    prev_accum = torch.zeros(n, device=device)
    ep_len = torch.zeros(n, dtype=torch.long, device=device)

    rows = []
    print(f"probing {args.episodes} standing-start episodes (checkpoint {args.checkpoint})")

    while len(rows) < args.episodes:
        obs = env.get_observations()
        with torch.no_grad():
            actions = policy(obs)
        _obs, _rew, dones, _extras = env.step(actions)
        ep_len += 1

        accum, _, _ = microduck_mdp._roulade_state(enum)
        omega_fwd = torch.nan_to_num(
            microduck_mdp._ROULADE_FWD_SIGN * asset.data.root_link_ang_vel_b[:, 1],
            nan=0.0,
        )
        forces = torch.nan_to_num(
            enum.scene.sensors["feet_ground_contact"].data.force, nan=0.0
        )
        force_mag = torch.norm(forces.sum(dim=1), dim=1)
        weight = enum.sim.model.body_mass.sum(dim=1) * GRAVITY
        ratio = force_mag / weight.clamp(min=1e-3)

        in_launch = accum <= LAUNCH_HI
        peak_force = torch.where(in_launch, torch.maximum(peak_force, ratio), peak_force)
        jv = asset.data.joint_vel[:, leg_joint_ids].abs().max(dim=1).values
        peak_leg_speed = torch.where(
            in_launch, torch.maximum(peak_leg_speed, jv), peak_leg_speed
        )
        vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
        peak_vz = torch.where(in_launch, torch.maximum(peak_vz, vz), peak_vz)

        c30 = (prev_accum < ANGLE_30) & (accum >= ANGLE_30) & torch.isnan(omega_30)
        omega_30 = torch.where(c30, omega_fwd, omega_30)
        step_30 = torch.where(c30, ep_len, step_30)
        c60 = (prev_accum < LAUNCH_HI) & (accum >= LAUNCH_HI) & (step_60 < 0)
        omega_60 = torch.where(c60, omega_fwd, omega_60)
        step_60 = torch.where(c60, ep_len, step_60)
        prev_accum = accum.clone()

        if dones.any():
            ids = dones.nonzero(as_tuple=False).squeeze(-1)
            _, max_accum, _ = microduck_mdp._roulade_state(enum)
            latch = enum._roulade_head_latch
            for i in ids.cpu().tolist():
                rows.append(
                    (
                        float(peak_force[i]),
                        float(peak_leg_speed[i]),
                        float(omega_30[i]),
                        float(omega_60[i]),
                        int(step_30[i]),
                        int(step_60[i]),
                        bool(latch[i]),
                        math.degrees(float(max_accum[i])),
                        float(peak_vz[i]),
                    )
                )
            peak_force[ids] = 0.0
            peak_leg_speed[ids] = 0.0
            peak_vz[ids] = 0.0
            omega_30[ids] = float("nan")
            omega_60[ids] = float("nan")
            step_30[ids] = -1
            step_60[ids] = -1
            prev_accum[ids] = 0.0
            ep_len[ids] = 0
            enum.reset(env_ids=ids)

    enum.close()

    m = len(rows)
    if m == 0:
        print("no episodes collected")
        return

    def _mean(vals):
        return sum(vals) / len(vals) if vals else float("nan")

    pf = [r[0] for r in rows]
    pl = [r[1] for r in rows]
    w30 = [r[2] for r in rows if not math.isnan(r[2])]
    w60 = [r[3] for r in rows if not math.isnan(r[3])]
    s60 = [r[5] for r in rows if r[5] >= 0]
    completed = sum(1 for r in rows if r[6] and r[7] >= math.degrees(GATE_LO))
    pvz = [r[8] for r in rows]
    print(f"evaluated {m} standing-start episodes (checkpoint {args.checkpoint})")
    print(f"  peak foot force x weight: mean={_mean(pf):.2f}  max={max(pf):.2f}")
    print(f"  peak leg joint speed:     mean={_mean(pl):.2f}  max={max(pl):.2f} rad/s")
    print(f"  peak upward CoM speed:    mean={_mean(pvz):.2f}  max={max(pvz):.3f} m/s")
    print(f"  omega at 30 deg:          mean={_mean(w30):.2f} rad/s  n={len(w30)}/{m}")
    print(f"  omega at 60 deg:          mean={_mean(w60):.2f} rad/s  n={len(w60)}/{m}")
    if s60:
        print(f"  steps to 60 deg:          mean={_mean(s60):.1f}  min={min(s60)}  max={max(s60)}")
    else:
        print("  steps to 60 deg:          none reached")
    print(f"  rolled over the head:     {completed}/{m} ({100 * completed / m:.1f}%)")


if __name__ == "__main__":
    main()
