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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="path to model_N.pt")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=200)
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

    ep_completed = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
    rows: list[tuple[float, bool, bool, float, float]] = []  # deg, latch, done, upright, z

    while len(rows) < args.episodes:
        obs = env.get_observations()
        with torch.no_grad():
            actions = policy(obs)
        _obs, _rew, dones, _extras = env.step(actions)

        _, max_accum, _ = microduck_mdp._roulade_state(env.unwrapped)
        latch = env.unwrapped._roulade_head_latch
        ep_completed |= latch & (max_accum >= GATE_LO)

        if dones.any():
            ids = dones.nonzero(as_tuple=False).squeeze(-1)
            asset = env.unwrapped.scene["robot"]
            q = asset.data.root_link_quat_w
            upright = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)
            z = (
                asset.data.root_link_pos_w[:, 2]
                - env.unwrapped.scene.terrain.env_origins[:, 2]
            )
            for i in ids.cpu().tolist():
                rows.append(
                    (
                        math.degrees(float(max_accum[i])),
                        bool(latch[i]),
                        bool(ep_completed[i]),
                        float(upright[i]),
                        float(z[i]),
                    )
                )
            ep_completed[ids] = False
            env.unwrapped.reset(env_ids=ids)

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


if __name__ == "__main__":
    main()
