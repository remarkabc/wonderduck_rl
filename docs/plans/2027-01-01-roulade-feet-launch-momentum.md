# Add Feet-Launch Momentum Reward to Fix Standstill Roulade Stall

## Goal
Improve the standstill forward-roll success rate by teaching the policy to
actively LAUNCH with its feet (kick/push off the floor) so the roll clears the
head-down tripod instead of stalling at ~60-120 deg.

## Scope
- Add one dense positive reward term `roulade_feet_launch` to the wonderduck
  roulade task and wire it into the reward config.
- Add a matching diagnostic metric and unit tests.
- Resume from `model_9750` (not a fresh run) and re-evaluate.

## Non-goals
- Do NOT reintroduce `roulade_head_pos_l2` (removed for the 11500 regression).
- Do NOT change the observation layout, reset/curriculum elan, or the ONNX
  export path (keep `default_joint_pos`/HOME untouched).
- Do NOT change `roulade_head_action_l2` (stays scoped to head_yaw/head_roll).

## Assumptions
- `feet_ground_contact_all` (found-only) is safe to read for the launch term; it
  does not feed the critic obs (that is plate-only `feet_ground_contact`, per
  `wonderduck_roulade_env_cfg.py` section 2b bug#3).
- `_ROULADE_FWD_SIGN * root_link_ang_vel_b[:,1]` is the forward-pitch rate and
  `_roulade_accum` is the supported-rotation progress (both used by every other
  roulade reward).

## Current State
- `roulade_feet_off` (weight 1.5): pays `head-contact * feet-OFF * omega>0` in
  60-180 deg. At the stall (omega~0, feet planted) it pays 0, so there is no
  gradient to START the kick.
- `roulade_pitch_track` (1.0): rewards the TUMBLE (4.5 rad/s, 10-300 deg), not
  the launch; closed for the first 10 deg.
- `roulade_countermovement` (0.5) rewards backward pre-load; `roulade_stall_tax`
  (-0.5) makes the tripod negative but does not teach the kick.
- The reset elan (`forward_vel_range`, `standing_omega_range`) is annealed to 0
  by iter 7000*24; `robot do roulade` starts from standstill.

## Proposed Approach
Add `roulade_feet_launch`: reward forward pitch rate WHILE the feet are still
planted, gated to the launch window (accum 0 -> ~60 deg). A LINEAR ramp
(`clamp(omega/omega_norm, 0, 1)`) keeps the gradient constant down to the stall
(same rationale as `roulade_pitch_track`).

Anti-farm: omega=0 -> 0 (no camping); feet must be planted (not a breakdance);
window closes at 60 deg so it never pays during the tumble.

Optional force-based variant (deferred): widen `feet_ground_contact_all` to
include `force` and reward the push impulse, if the velocity term is
insufficient.

## Step-by-Step Plan
1. Add `roulade_feet_launch` to `src/mjlab_microduck/tasks/mdp.py` (after
   `roulade_feet_off`).
2. Wire it into `wonderduck_roulade_env_cfg.py` section 9a, weight 1.0.
3. Add `roulade_diag_feet_launch` and register it in `_diag_metrics`.
4. Add unit tests (cfg guard + pure-function gating).
5. Resume from `model_9750` (~500 iters) and re-eval.

## Files to Change
- `src/mjlab_microduck/tasks/mdp.py`
- `src/mjlab_microduck/wonderduck/tasks/wonderduck_roulade_env_cfg.py`
- `tests/test_roulade_cfg.py`
- `tests/test_roulade_feet_launch.py` (new)

## Validation / Test Plan
- `uv run --with pytest pytest tests/test_roulade_cfg.py tests/test_roulade_feet_launch.py -q`
- Build the config (import) to confirm the term registers without error.
- `uv run python scripts/eval_roulade_standing.py <new_ckpt>` and compare
  roll-rate / stand-up-rate against a `model_9750` baseline recorded first.

## Risks and Rollback
- Reward could encourage a slow tip-over without a real kick -> bounded by the
  60 deg window + `roulade_stall_tax` + `roulade_feet_off`/progress.
- Weight too high drowns the landing annuity -> start at 1.0, tune down.
- Rollback is a one-line revert; no obs/reset/export shape changes, so
  `model_9750` ONNX stays valid.

## Open Questions
- `angle_hi` (60 vs 90 deg) and `omega_norm` (2.0 vs 4.5): settle via a short
  eval sweep.
- Whether to add the force-based variant later.
