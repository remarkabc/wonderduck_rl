# Retune 3: force-based feet-launch reward + launch probe

## Goal
Price the leg push-off directly (feet ground-reaction force above body
weight) instead of the indirect velocity form, and add a probe to quantify the
launch in sim. Resume from 9750 after the change.

## Evidence
- model_10500 eval: 100% roll + stand-up held, head whip GONE (neck 422 -> 63
  hits), but the leg launch is still weak: countermovement ~0, feet_launch 0.04.
- Old roulade_feet_launch rewarded forward omega while feet planted (the
  RESULT, not the push) -> could not see a limp push.

## Changes
- mdp.roulade_feet_launch: FORCE-based
    reward = window(accum in [0,60deg]) * clamp(relu(F_feet - m*g)/(force_span*m*g), 0, 1)
  F_feet = net foot contact force magnitude (feet_ground_contact, plate sensor);
  m*g = body weight from env.sim.model.body_mass (tracks DR mass scaling).
- cfg 9a: feet_sensor_name feet_ground_contact, force_span 1.0, weight 1.5.
- mdp.roulade_diag_feet_launch: updated params.
- scripts/probe_roulade_feet_launch.py: new launch probe.
- tests: force-based gating unit test + cfg param guard.

## Probe usage
    uv run python scripts/probe_roulade_feet_launch.py <ckpt> --episodes 64
Reports: peak foot force x weight, omega at 30/60 deg, peak leg joint speed,
steps to 60 deg, rolled-over-the-head %.

## Validation
    uv run --with pytest pytest tests/test_roulade_cfg.py tests/test_roulade_feet_launch.py -q
    uv run python scripts/probe_roulade_feet_launch.py <ckpt>  # baseline then after resume

## Open
- force_span / weight tuned after seeing the probe baseline.
- If plate-only force misses the push, widen feet_ground_contact_all to include force.
