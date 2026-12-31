"""Open-loop neck/head pitch authority probe (sim-only, no checkpoint needed).

Question: can the simulated neck servo PHYSICALLY hold the 0.19 kg head level, or
does gravity saturate it? Decides whether the post-roll "head down" is a
reward-tuning problem or an actuator/geometry limit.

Method: pin the trunk upright at its reset pose (balancing is not a confound),
sweep a 2D grid of the neck_pitch × head_pitch ACTION offsets (delta from HOME;
negative neck_pitch = tilt the head up, positive head_pitch = chin tuck), let the
neck settle, and read the steady-state joint positions PLUS the head body's
forward-axis world pitch (fwd_z; 0 = level, <0 = nose down). Equilibrium is
independent of the initial pose, so the table maps command -> held pose directly.

RESULT (2026-12-31): the servo is NOT saturated — it tracks HOME+action within a
few degrees across the whole range (head can reach -43..+49 deg), and HOME
(neck_pitch +23.6, head_pitch +20.0) holds the head level (+2.9 deg). So the
residual post-roll "head down" (~-11 deg at model_10750) is a policy choice (it
commands neck_pitch ~-10 deg below HOME), i.e. the position penalty's deadband
was too wide to price it — not a physical limit.

Usage:
    uv run python scripts/probe_head_pitch_authority.py [--steps 120]
"""
from __future__ import annotations

import argparse
import math

import torch

import mjlab_microduck.tasks  # noqa: F401  (populate registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import matrix_from_quat
from mjlab.utils.torch import configure_torch_backends


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=150)
    args = parser.parse_args()

    configure_torch_backends()

    env_cfg = load_env_cfg("Mjlab-Roulade-Flat-Wonderduck", play=True)
    # Standing-only, zero élan, no mid-roll — a clean upright trunk.
    st = env_cfg.events["set_roulade_state"].params
    st["standing_prob"] = 1.0
    st["midroll_prob"] = 0.0
    st["forward_vel_range"] = (0.0, 0.0)
    st["standing_omega_range"] = (0.0, 0.0)
    env_cfg.curriculum.pop("roulade_spawn_mix", None)
    env_cfg.curriculum.pop("roulade_elan", None)

    # 2D grid over the neck_pitch / head_pitch ACTION offsets (delta from HOME).
    np_acts = [-0.6, -0.4, -0.2, 0.0, 0.2]
    hp_acts = [-0.6, -0.4, -0.2, 0.0, 0.2]
    combos = [(n, h) for n in np_acts for h in hp_acts]
    env_cfg.scene.num_envs = env_cfg.scene.terrain.num_envs = len(combos)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env.reset()
    asset = env.scene["robot"]

    ids, names = asset.find_joints(r"^(neck_pitch|head_pitch)$")
    name_to_id = {n: int(i) for i, n in zip(ids, names)}
    np_id = name_to_id["neck_pitch"]
    hp_id = name_to_id["head_pitch"]
    hp_home = asset.data.default_joint_pos[:, hp_id]
    np_home = asset.data.default_joint_pos[:, np_id]
    print(f"head_pitch HOME (deg): {math.degrees(float(hp_home[0])):+.1f}")
    print(f"neck_pitch HOME (deg): {math.degrees(float(np_home[0])):+.1f}")

    # Head body world orientation (to see which pose = head facing forward/level).
    b_ids, _ = asset.find_bodies(r"^head_roll$")
    head_bid = int(b_ids[0])

    # Pin the trunk at its reset pose (upright) so the legs cannot tip it.
    base_pos = env.sim.data.qpos[:, 0:3].clone()
    base_quat = env.sim.data.qpos[:, 3:7].clone()

    action = torch.zeros((len(combos), env.action_manager.action.shape[-1]), device=device)
    for i, (n, h) in enumerate(combos):
        action[i, 5] = n  # neck_pitch (delta from HOME)
        action[i, 6] = h  # head_pitch (delta from HOME)

    hp_hist: list[torch.Tensor] = []
    np_hist: list[torch.Tensor] = []
    fz_hist: list[torch.Tensor] = []
    for step in range(args.steps):
        env.step(action)
        env.sim.data.qpos[:, 0:3] = base_pos
        env.sim.data.qpos[:, 3:7] = base_quat
        env.sim.data.qvel[:, 0:6] = 0.0
        if step >= args.steps - 10:
            hp_hist.append(asset.data.joint_pos[:, hp_id].clone())
            np_hist.append(asset.data.joint_pos[:, np_id].clone())
            # world z-component of the head body's local +x axis (forward):
            # ~0 => head faces forward/level, <0 => pitched down.
            q = asset.data.body_link_quat_w[:, head_bid]
            R = matrix_from_quat(q)
            fz_hist.append(R[:, 2, 0].clone())

    hp_mean = torch.stack(hp_hist).mean(0)
    np_mean = torch.stack(np_hist).mean(0)
    fz_mean = torch.stack(fz_hist).mean(0)

    print(f"neck/head pitch grid probe (steps={args.steps}, trunk pinned upright)")
    hdr = (f"{'np_act':>8} {'hp_act':>8} | {'np_pos':>8} {'hp_pos':>8} | "
           f"{'fwd_z':>7} {'pitch_deg':>9}")
    print(hdr)
    print("-" * len(hdr))
    for i, (n, h) in enumerate(combos):
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(fz_mean[i])))))
        print(
            f"{math.degrees(n):+8.1f} {math.degrees(h):+8.1f} | "
            f"{math.degrees(float(np_mean[i])):+8.1f} "
            f"{math.degrees(float(hp_mean[i])):+8.1f} | "
            f"{float(fz_mean[i]):+7.3f} {pitch:+9.1f}"
        )
    env.close()


if __name__ == "__main__":
    main()
