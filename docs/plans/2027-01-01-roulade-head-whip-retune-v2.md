# Retune 2: close the neck-pitch whip hole (head_roll -> legs)

## Goal
Continue the 9750 -> hardware transfer retune. Retune 1 fixed the head_roll
whip but the whip migrated to neck_pitch/head_pitch. Close that hole and drive
peak omega toward ~4.5 without losing roll success.

## Evidence (model_10000 eval, after retune 1)
- 100% rolled AND stood up (224/224) - success held.
- head_roll FIXED: dof_limit_hits_head_roll 247 -> 61, command +24.6 -> +2.6 rad,
  actual +18.4 -> +1.4 deg.
- BUT whip MIGRATED to neck_pitch/head_pitch: dof hits 0/7 -> 176/185;
  post-roll head thrown BACK +55/+83 deg (was -36/-69 droop).
- peak omega 6.38 mean / 8.10 max (still above 4.5); pitch_track_error 0.65.
- over-rotation: max rotation 686 deg (was 373); hip hits 1.7 -> 71.4.
- countermovement still ~0 (0.0016) - legs still not pre-loading.

## Changes (wonderduck_roulade_env_cfg.py section 9)
| Term | From | To | Why |
|---|---|---|---|
| roulade_head_action_l2 joint_indices | (7, 8) | (5, 6, 7, 8) | price the migrated pitch-joint whip (post-roll) |
| neck_action_rate_l2 weight | -0.3 | -0.5 | stronger during-roll flail tax |
| roulade_overspeed omega_max | 4.5 | 4.0 | drive peak omega 6.4 -> ~4.5 |

Note: head_action_l2 stays an ACTION penalty (post-roll gated) - it is NOT the
removed POSITION head_pos_l2, so it does not pin the head to HOME.

## Resume command (from the retune-1 checkpoint)
    uv run train Mjlab-Roulade-Flat-Wonderduck \
      --init-checkpoint <path>/model_10000.pt --agent.max_iterations 500

## Watch (TensorBoard)
- diag/dof_limit_hits_neck_pitch and head_pitch DOWN (from ~176/185)
- diag/dof_limit_hits_neck total DOWN (from ~422)
- Metrics/roulade_peak_omega DOWN (from 6.4 toward ~4.5)
- post-roll neck_pitch/head_pitch toward 0 (from +55/+83 deg)
- rolled AND stood up stays high; watch over-rotation (max rotation 686 -> <400)

## Validate
    uv run python scripts/eval_roulade_standing.py <new_ckpt> --episodes 200
Accept: roll >= ~90%, neck pitch/head pitch limit-hits << 100/ep, peak omega
~4.5, post-roll head level, then hardware test.

## Risks and rollback
- Extending the action penalty to the pitch pair could hurt the post-roll
  stand-up (the pitch joints help hold the head up) - watch "rolled AND stood
  up" %; back off the weight if it drops.
- overspeed 4.0 may drop roll % if the policy cannot clear the top - raise
  feet_launch before backing off overspeed.
- Rollback = revert the 3 one-line edits.
