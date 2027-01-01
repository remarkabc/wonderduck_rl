# Retune Plan: shift roulade momentum from head-whip to leg-launch

## Goal
Keep sim roll ~100% while moving the momentum SOURCE from the `head_roll` whip
to the legs, so the policy transfers to the real robot. Judge success on
`dof_limit_hits_head_roll` and peak omega going DOWN (not just roll %, already
100%).

## Current evidence (model_9750 eval, 224 standing-start episodes)
- 100% sim success (head latch / rolled / stood up 224/224), 99.1% full roll.
- Head-whip powered: peak omega 7.30 rad/s (max 8.49), dof_limit_hits_head_roll
  247/ep, head_roll commanded +24.6 rad (post-roll +1674 rad), pinned at the
  +17 deg stop; post-roll neck/head pitch -36/-69 deg.
- Legs idle: countermovement reward 0.0015, 0/224 wound back.

## Changes (wonderduck_roulade_env_cfg.py section 9)
| Term | From | To | Why |
|---|---|---|---|
| roulade_feet_launch | weight 1.0 | 1.5 | strengthen leg push-off (transferable momentum) |
| roulade_countermovement | weight 0.5 | 1.0 | make the backward pre-load fire (currently ~0) |
| roulade_head_action_l2 | weight -0.15 | -0.5 | price the post-roll head_roll command |
| roulade_overspeed | omega_max 5.0 | 4.5 | cap the 7.3 rad/s whip at the natural tumble |
| neck_action_rate_l2 | weight -0.1 | -0.3 | penalize the neck flail rate during the roll |

No obs / reset / export changes -> 9750 resume and ONNX export stay valid.

## Resume command
    uv run train Mjlab-Roulade-Flat-Wonderduck \
      --init-checkpoint /path/to/model_9750.pt --agent.max_iterations 500

## Watch (TensorBoard)
- diag/dof_limit_hits_head_roll DOWN (from ~247/ep toward <100)
- Metrics/roulade_peak_omega DOWN (from 7.3 toward ~4.5)
- diag/feet_launch and diag/countermovement UP (legs firing)
- Episode_Reward/roulade_landing_composite and roulade_stand_tax stay high

## Validate
    uv run python scripts/eval_roulade_standing.py <new_ckpt> --episodes 200
Accept: roll >= ~90% AND head_roll hits << 100/ep AND peak omega ~4.5, then
hardware test.

## Risks and rollback
- Raising head_action_l2 can hurt stand-up (the +18 deg brace helps sim
  stand-up) -> raise in steps, watch "rolled AND stood up" %.
- Tightening overspeed can drop roll % if the policy needs the whip to clear
  the top -> raise feet_launch before backing off overspeed.
- Rollback = revert the 5 one-line weight edits.
