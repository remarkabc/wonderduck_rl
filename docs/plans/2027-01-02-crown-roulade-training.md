# Crown Roulade (Wonderduck) Training — Consolidated, Compact, Efficient

## Goal
Train the forward roll **over the crown of the head** on the **Wonderduck** robot
(`Mjlab-Roulade-Flat-Wonderduck`), **from scratch at 8192 envs**, with a compact
reward stack consolidating all previous experience (microduck runs 1–5 + Wonderduck
retunes 1–4). Success = sim roll ≈ 100% **with momentum from the legs, not the
head_roll whip**, deployable from a true standstill.

## Scope
- Branch **`roulade`**; target task **`Mjlab-Roulade-Flat-Wonderduck`**.
- Port the Wonderduck crown-roulade mechanism from `dev` onto `roulade`
  (cherry-pick the Wonderduck-specific pieces, **reviewing each change**).
- **Consolidate** the reward stack (~15 terms) and **rename** diag metrics to the
  compact set.
- Add a single rollout eval script `scripts/eval_roulade.py` (no TensorBoard dump).
- Train **from scratch** (no `--init-checkpoint`) at **`--env.scene.num-envs 8192`**
  (num_envs passed on the CLI; cfg default stays 4096).

## Non-goals
- No change to microduck behaviour (base `microduck_roulade_env_cfg.py` untouched;
  mdp changes stay backwards-compatible for the microduck defaults).
- No export / ONNX / hardware work in this task.
- No re-measurement of the head axis (use the measured constant).
- No port of the old regression-guard tests; at most one config-build smoke test.

## Assumptions
- Commands run from the repo root (`d:\Study\Repo\wonderduck_rl`).
- The `dev` Wonderduck roulade is the reference; only the pieces listed below are
  ported, not `dev`'s full history.
- `WONDERDUCK_HEAD_TOP_AXIS = (0.0613, 0.0, 0.9981)` (on `head_roll`) is correct
  and load-bearing; the measurement script is debug-only and out of scope.

## Current State
- `dev`: full Wonderduck crown roulade — `wonderduck_roulade_env_cfg.py` (533
  lines), `wonderduck/tasks/__init__.py` registration, +16 mdp reward/diag funcs,
  plans/scripts/tests.
- `roulade` == `main`: **no** Wonderduck roulade (only microduck
  `microduck_roulade_env_cfg.py`). The Wonderduck robot subpackage exists
  (`wonderduck/robot`, `wonderduck/tasks/*`), the roulade task is unregistered and
  `mdp._head_top_down` is hardcoded to microduck `jaw_soft` / `_HEAD_TOP_AXIS`.

## Previous Experience (consolidated, unchanged)
1. One progress signal (support+flatness gated, rate capped).
2. Crown latch mandatory (head-top axis, not face/side).
3. Landing = state-gated broad reach + sharp finish + negative crumple basin.
4. Reverse curriculum + élan (annealed to zero).
5. **Momentum = legs, not head** (`head_roll` 0.19 kg + `rear_module` 0.13 kg = heavy pivot).
6. Recenter head (action), don't pin it (position penalty = 11500 regression).
7. Natural tumble speed band ~4.5 rad/s.
8. Attempt-taxes gated by phase.

## Proposed Approach
### Consolidated reward stack (Wonderduck cfg overrides the microduck base)
| Term | Replaces | Wt | Purpose |
|---|---|---|---|
| `roulade_progress` | keep | 8.0 | one progress signal |
| `roulade_head_pivot` | keep | 2.0 | pivot over crown + chin tuck |
| `roulade_launch` | feet_launch + launch_vz + countermovement | 2.5 | leg push × upward vz + pre-load |
| `roulade_tumble_speed` | pitch_track + overspeed | 1.0 | speed band ~4.5 + whip tax |
| `roulade_landing` | landing_composite + upright_after_roll + height_after_roll + landing_sharp | 6.0 | completion-gated broad reach + sharp finish |
| `roulade_stand_tax` | keep | 5.0 | negative crumple basin |
| `roulade_rise_velocity` | keep | 0.75 | exit-rise bootstrap |
| `roulade_stall_tax` | keep separate | −0.5 | anti head+feet tripod (50–140°) |
| `roulade_head_action_l2` | keep | −0.5 | post-roll head recenter (action) |
| `roulade_plane` | sagittal + lateral_vel + flatness | −0.5 | stay sagittal |
| `action_rate_l2` | keep | −0.1→−0.2 | smoothness |
| `neck_action_rate_l2` | keep | −0.5 | head-flail damping |
| `gentle_landing` | keep | +0.002→0.005 | impact |
| `self_collisions` | keep | −0.1 | light self-contact |
| `arrival_damping` | keep | 0→−0.05 | settle polish |

Base-only regularisers kept: `joint_torque_rate_l2`, `body_ang_vel`, `angular_momentum`.

### Diag metrics (renamed to compact set)
`diag/omega_peak`, `diag/omega_at_head`,
`diag/dof_limit_hits_{neck_pitch,head_pitch,head_yaw,head_roll}` (4 neck joints),
`diag/stall`, `diag/launch`, `diag/tumble_speed`.
Dropped: `action_saturation`, `omega_decay_60_90`, `split_reward`, ankle/knee/hip hits.

### Curriculum (4)
`roulade_spawn_mix` · `roulade_elan` (anneal to 0 by 7000×24) ·
`action_rate_weight` (−0.1→−0.2) · polish ramp (`arrival_damping` etc.).

### Crown-roulade evaluation contract (`scripts/eval_roulade.py`)
Per episode, print the signals + a verdict:
`crown_roulade: YES` iff all hold, else `NO — <first failing reason>` in order:
1. `latch` (crown axis down in [20°,170°]) → `no crown contact`
   (sub-reason: never touched head / touched but crown not down / outside window)
2. `max_accum ≥ 260°` → `did not roll over`
3. `peak_omega ≤ 5.5` → `head-whip`
4. `upright ∧ z ≥ home−0.01` → `crumpled (no stand-up)`
5. post-roll head ≈ 0 → `head not recentered`
Summary: roll-over-head %, stand-up %, crown_roulade %, the failure-reason histogram,
plus `diag/` equivalents.

## Step-by-Step Plan
1. Save this plan.
2. `mdp.py` (port from dev, consolidated):
   - make `_head_top_down` overridable (`env._roulade_head_body`/`_roulade_head_axis`,
     microduck defaults);
   - extend `_roulade_state`/`_update_roulade_accum` with the slim diag state
     (`_roulade_min_accum`, `_roulade_peak_abs_omega`, `_roulade_gate_step`,
     `_roulade_omega_at_head`, `_roulade_dof_hits`) + `_ROULADE_GATE_LO`;
   - extend `reset_roulade_state` (`standing_omega_range` élan + diag resets +
     joint-limit clamp of mid-roll spawns);
   - add consolidated `roulade_launch`, `roulade_tumble_speed`, `roulade_landing`,
     `roulade_plane`; add kept `roulade_stall_tax`, `roulade_head_action_l2`;
   - add diag funcs `roulade_diag_{omega_peak,omega_at_head,dof_limit_hits,stall,launch,tumble_speed}`.
3. Create `wonderduck_roulade_env_cfg.py`: port robot/sensors/head-axis/height/
   DR/obs-noise/élan from dev, **collapse reward section to the compact stack**,
   wire the renamed diag metrics.
4. Register `Mjlab-Roulade-Flat-Wonderduck` in `wonderduck/tasks/__init__.py`.
5. Create `scripts/eval_roulade.py` with the verdict contract above.
6. Smoke-test: import cfg, build the env with small num_envs, run a few steps.

## Files to Change
- `src/mjlab_microduck/tasks/mdp.py`
- `src/mjlab_microduck/wonderduck/tasks/wonderduck_roulade_env_cfg.py` (new)
- `src/mjlab_microduck/wonderduck/tasks/__init__.py`
- `scripts/eval_roulade.py` (new)
- `docs/plans/2027-01-02-crown-roulade-training.md` (this file)

## Validation / Test Plan
- `ruff`/`python -c "import ..."` on the new modules.
- Build the env (`ManagerBasedRlEnv(cfg=..., device="cpu")`, num_envs=2), step a few
  times, assert no exception and the diag metric terms evaluate.
- `eval_roulade.py` prints the verdict lines and summary; run once on a checkpoint
  when available.

## Risks and Rollback
- From scratch + heavy head → discovery risk; carried by reverse-curriculum + élan
  + compact stack. If stalled: raise stage-0 mid-roll prob / élan.
- 8192 envs may OOM → drop to 4096 (curricula unaffected).
- `roulade_launch` too high → slow tip-over; `roulade_tumble_speed` too tight → apex
  stall.
- Rollback = revert the consolidated terms one by one; obs/action/export untouched.
- Microduck regression risk: keep all new mdp defaults identical to microduck's
  (microduck cfg never sets the overrides, so it gets the old behaviour back).

## Open Questions (resolved)
1. Port onto `roulade` as a clean consolidation, reviewing each cherry-picked
   change → yes.
2. Rename diag metrics to the compact set → yes.

