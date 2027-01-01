# Retune 3b: knee-bend jump launch reward (roulade_launch_vz)

## Goal
Reward the human-style launch: bend the knees then extend to throw the CoM UP
before the feet leave the ground (the launch is confined to 0-60 deg; after the
head plants the feet dangle).

## Evidence
- model_10500 probe: sim feet push 1.72x weight (omega@60 = 4.63, 100% roll),
  but on the real robot the feet lift off once the head plants -> the launch must
  happen in 0-60 deg and needs the CoM thrown up (knee-bend jump).
- Force-based roulade_feet_launch prices the push; this adds the LEAP.

## Change
New reward roulade_launch_vz (mdp.py):
    reward = feet_planted * window(accum in [0,60deg]) * clamp(vz / vz_scale, 0, 1)
vz = trunk upward linear velocity (world z). vz_scale 0.5 m/s -> full reward.
Weight 1.0. Anti-farm: feet must be planted (closes at take-off), and the
accumulator support gate blocks pure-jump progress.

Also: roulade_diag_launch_vz (Metrics/roulade_launch_vz, diag/launch_vz) and a
peak upward CoM speed line in scripts/probe_roulade_feet_launch.py.

## Files
- src/mjlab_microduck/tasks/mdp.py
- src/mjlab_microduck/wonderduck/tasks/wonderduck_roulade_env_cfg.py
- tests/test_roulade_feet_launch.py
- tests/test_roulade_cfg.py
- scripts/probe_roulade_feet_launch.py

## Validation
    uv run --with pytest pytest tests/test_roulade_cfg.py tests/test_roulade_feet_launch.py -q
    uv run python scripts/probe_roulade_feet_launch.py <ckpt> --episodes 64
Then resume from 9750 and re-probe (expect launch vz + omega@60 to rise).

## Open
- vz_scale 0.5 m/s and weight 1.0 tuned after the first probe.
