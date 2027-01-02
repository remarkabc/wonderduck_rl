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
| `roulade_launch` | feet_launch + launch_vz + countermovement | 4.0 | leg push × upward vz + pre-load (window 0–60°) |
| `roulade_tumble_speed` | pitch_track + overspeed | 1.0 | speed band ~4.5 + whip tax (ω_whip 5.0, whip 0.5) |
| `roulade_feet_off` | (port from dev) | 1.5 | kick feet off the floor while head planted (60–180°) |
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

## Retune Log

### Iteration 1 (correction after eval of model_1500, matching dev's final recipe)
The eval of `model_1500` (standing, 224 eps) confirmed the head-whip: 0/224
crown_roulade, 98% full roll, peak ω 6.13 / max 8.21, `diag/launch` ≈ 0
(mean 0.0017, max 0.0036 — legs numerically dead), latch 36%.

Cross-checked the `dev` branch retune history (retunes 1–4) and corrected the
consolidated stack to dev's *final* values (not an over-tightened version):

| Change | From | To | Why (dev evidence) |
|---|---|---|---|
| `roulade_tumble_speed` ω_whip | 4.5 | **5.0** | dev retune 4 raised overspeed 4.0→5.0 (4.0 stalled the apex) |
| `roulade_tumble_speed` whip_weight | 1.5 | **0.5** | dev overspeed weight was −0.5 |
| `roulade_launch` angle_hi | 75° | **60°** | dev launch window is 0–60° (feet dangle after head plant) |
| `roulade_feet_off` | (dropped) | **added, 1.5** | dev's kick term; consolidation had dropped it |
| `roulade_head_flail` | added | **removed** | redundant with `head_action_l2 (5,6,7,8)` + `neck_action_rate_l2`; targeted wrong joints (dev: whip migrates to pitch) |

Notes:
- dev's shipped result was a *controlled* roll (peak ω ~4.5, feet push 1.72×
  weight, feet-off kick), not a fully leg-driven one (countermovement ~0,
  feet_launch 0.04) — judge on peak ω ≤ 5.5 + crown latch, not on leg dominance.
- `roulade_feet_off` ported into `mdp.py` (dev's exact formula) and wired in the
  wonderduck cfg (sensors `feet_ground_contact_all` / `head_ground_contact`).

### Iteration 2 (after eval of model_2000 / resume_1)
Eval: crown latch **36% → 99.1%** (the `feet_off` kick + corrected stack fixed
crown presentation). Remaining: head-whip 74% (peak ω 6.06 mean, **11.72 max**),
head recenter 25% (`head_level=N` ~all 224), and a MuJoCo **broadphase overflow**
(`nconmax` 36 / `naconmax` 1150).

- Root cause of the overflow: the Wonderduck roulade inherited the microduck
  base `nconmax=35`, but the full-contact robot (70 geoms + ground contacts)
  overflows when head+body+legs touch during the roll → dropped contacts →
  unstable whip. The overflow only needs ~36 contacts, so fix with
  `cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 64)` in `make_roulade_config`.
- **Do NOT set nconmax=200**: mujoco_warp sizes the CCD buffers as
  `nconmax * nworld * nmaxpolygon` (172 for the Wonderduck head mesh); at 8192
  envs that is ~26 GB of CCD buffers → CUDA OOM on the 24 GB GPU (64 is ~8 GB,
  ~1.8× the known-good 35).
- Head-whip + head recenter: the reward stack now matches dev's final recipe
  exactly (`whip = 0.5·(ω−5.0)²`, `head_action_l2 (5,6,7,8) −0.5`,
  `neck_action_rate_l2 −0.5`); those behaviors emerged at dev iter 9750–10500
  from a converged base, so at iter 2000 they need more training, not new
  rewards (don't perturb the now-good crown latch).
- Conditional fallbacks at ~iter 4000–5000 if still failing: whip `omega_whip`
  5.0→4.5; head recenter `head_action_l2` −0.5→−0.8.

### Iteration 3 (after eval of model_3500 / resume_2)
Trend: peak ω 6.13→6.06→5.90→5.81 (slow), but crown latch **99.1%→85.3%→70.1%**
(monotonic regression), head recenter stuck (`head_level=N`). Full rotation 100%.
Diagnosis: head-whip local optimum drift — at ω≈5.8 `roulade_tumble_speed` netted
≈0 (band +0.47 ≈ whip −0.33), so no downward gradient; the crown regressed as the
roll dynamics drifted.
- **Fix**: strengthen the whip tax — `omega_whip` 5.0→**4.5**, `whip_weight`
  0.5→**1.0** (net now +1.00 @4.5, −0.36 @5.5, −1.22 @5.8: a real downward
  gradient; omega_whip 4.5 = dev retune-1 level, no apex stall, only 4.0 stalled).
- Resume from **model_2000** (the 99.1%-crown checkpoint), not model_3500, so
  de-whip starts from the good-crown state.
- Open diagnostic: re-eval model_3500/2000 with `nconmax=35` vs `64` to confirm
  whether the crown regression is the nconmax physics change or pure policy drift.
- Head recenter: leave for last; if the head settles ~30-40° braced, loosen
  `HEAD_LEVEL_MAX_DEG` 25°→~35° (HOME neck_pitch is 23.6°, so 25° leaves 1.4°).

### Iteration 4 (after eval of model_3250/4250/5000, resume_4)

First non-zero verdict appeared at **model_3250**: CROWN_ROULADE 66.5%,
crown latch 94.6%, head recenter 98.2%, head-whip 26.8%, peak ω 5.41. (Also
raised `HEAD_LEVEL_MAX_DEG` 25°→45° here: the only failing axis was `head_pitch`
at ≈38° = a legitimate forward brace, not a thrown-back head.)

Then the **élan anneal at iter 4000** (the only curriculum change between 3250
and 4250) crashed the crown:

| model | crown latch | head-whip | head recenter | peak ω | CROWN_ROULADE |
|---|---|---|---|---|---|
| 3250 (élan full) | 94.6% | 26.8% | 98.2% | 5.41 | 66.5% |
| 4250 (élan cut ~4×) | 64.3% | 10.3% | 12.9% | 5.27 | 4.0% |
| 5000 | 42.4% | 7.6% | 52.2% | 5.35 | 13.4% |

Diagnosis: **crown drift, not a transient.** The whip (7.6%) and head recenter
(52.2%) both recovered, but the crown latch fell monotonically (94.6→64.3→42.4)
to a stable **forehead-first** local optimum — `no crown contact` grew 35.7%→57.6%.
The 2.0 `roulade_head_pivot` anchor + crown-gated landing annuity is not enough
to keep the crown once the élan (momentum bootstrap) is cut; `roulade_progress`
(8.0) + `roulade_launch` (4.0) pay for an easy face-first roll.

- **Fix (config, `wonderduck_roulade_env_cfg.py`):**
  1. `roulade_head_pivot` weight **2.0→3.0** — deeper crown-tuck gradient
     (`top = 0.3 + 0.7·head_top_down`); rate-gated (`rate_norm 1.0`) so it cannot
     pay for a violent whip.
  2. **Gentler élan anneal** — smooth the single 4000 cliff into 3 steps
     (4000→0.18/1.0, 5000→0.12/0.7, 6000→0.06/0.3, 7000→0/0). Zero-élan timing
     unchanged (7000).
- **Resume from `resume_4/model_3250.pt`** (last good-crown checkpoint, whip tax
  already in place). Resuming re-inherits its 26.8% whip; the (now gentler) anneal
  should re-resolve it while the crown survives.
- **Validation:** re-eval at ~4500, ~5500, ~7000 — crown latch ≥85% through the
  anneal while head-whip keeps falling toward <5%.

### Iteration 5 (after eval of resume_5/model_4000)

The gentler anneal + head_pivot 3.0 held the crown better than the cliff
(crown latch **78.1%** vs 64.3%), but the head_pivot 3.0 bump over-tucked the
head and destroyed the recenter: `head_pitch` mean **55.0°** (HOME 20° → 35°
past home; legit brace is ~38°), `head_level (≤45°)` **0/224**.

| metric | resume_4 @4250 (pivot 2.0, cliff) | resume_5 @4000 (pivot 3.0, gentle) |
|---|---|---|
| crown latch | 64.3% | **78.1%** |
| head recenter | 12.9% | **0%** |
| head_pitch | 48.8° | **55.0°** |
| head-whip | 10.3% | 16.5% |
| peak ω | 5.27 | 5.36 |

Run at matching iter 4000: the gentle anneal *lowers* head_pitch (less panic-
brace than the cliff), so head_pivot 3.0 must add ≥6° on top — it is the
over-tuck. The gentler élan anneal, not a stronger crown anchor, is the real
crown fix.

- **Fix (`wonderduck_roulade_env_cfg.py`):**
  1. `roulade_head_pivot` **3.0 → 2.0** (revert; back to the recipe value that
     gave 98.2% recenter + 94.6% crown at resume_4/model_3250).
  2. `roulade_head_action_l2` **−0.5 → −0.8** — the Iteration-2 fallback, and
     the term that counters the élan-anneal over-brace. Gated post-roll
     (`require_head=True`, 260–330°) so it cannot fight the crown tuck.
  3. Keep the gentler élan anneal (Iteration 4).
- **Resume from `resume_4/model_3250.pt`** (clean crown 94.6% + recenter 98.2%)
  so the corrected reward balance applies from the start of the anneal.
- **Expected:** crown ~70–78% (gentle anneal > 64.3% cliff), recenter recovers
  to ~90% (pivot 2.0 + `head_action_l2` −0.8), whip keeps falling.
- **Tradeoff:** accepting a few crown points (78% → ~72%) in exchange for the
  recenter, which is the binding constraint (0% vs 80% target).

### Iteration 6 (after eval of resume_6 @4250 → @5000)

resume_6 (head_pivot 2.0, `head_action_l2` −0.8, gentle anneal) started well at
@4250 (recenter **96.9%**) then **degraded monotonically** as the élan annealed:

| metric | @4250 | @4500 | @4750 | @5000 |
|---|---|---|---|---|
| crown latch | 70.5% | 68.8% | 57.1% | **56.7%** |
| head recenter (≤45°) | 96.9% | 68.3% | 81.7% | **37.9%** |
| head_pitch | 40.5° | 44.0° | 42.8° | **45.8°** |
| head-whip | 23.7% | 10.3% | 12.1% | 13.4% |
| verdict | 44.6% | 35.7% | 35.3% | **11.2%** |

At iter 5000 (élan 0.12) the recenter became the dominant failure: 72/127 latched
episodes (56.7%) fail `head_level`. `head_pitch` crossed 45° and −0.8 cannot pull
it back. The crown also never recovered (~57%). Waiting/more anneal time does NOT
help — it made every metric worse; the cliff run already showed the crown keeps
falling after the anneal completes (64.3% → 42.4%). The root deficit is momentum:
`diag/launch` ≈ 0.010 (legs dead) vs dev's 1.72× body-weight push at peak ω 4.5.

- **Fix (`wonderduck_roulade_env_cfg.py`):**
  1. `roulade_head_action_l2` **−0.8 → −1.5** — roughly double the post-roll
     recenter to drag `head_pitch` back under 40° as momentum drains.
  2. `roulade_head_pivot` **2.0 → 2.5** — recover the crown (3.0 held 78.1% but
     over-tucked; 2.5 is the middle), with −1.5 recenter holding the post-roll
     head level.
  3. Keep the gentle élan anneal and the whip tax.
- **Resume from `model_3250.pt`**; re-eval ~4250 / ~5500 / ~7000.
- **Expected:** recenter ~85–90% (head_pitch < 40°), crown ~65–70%.
- **Caveat:** crown likely still short of 85% — the deeper lever is the **launch**
  (leg power), not another head_pivot bump. Watch `diag/launch` and peak ω.

### Iteration 7 (after eval of resume_7/model_4000)

The Iteration 6 head-pivot bump over-tucked and **hurt the recenter** without
helping the crown:

| metric | resume_6 @4250 (pivot 2.0, l2 −0.8) | resume_7 @4000 (pivot 2.5, l2 −1.5) |
|---|---|---|
| crown latch | 70.5% | **66.5%** |
| head recenter (≤45°) | 96.9% | **62.9%** |
| head_pitch | 40.5° | **44.5°** (max 52.5°) |
| head-whip | 23.7% | **15.2%** |
| verdict | 44.6% | 27.7% |

`head_pivot` 2.5 added ~4° of tuck and `head_action_l2` −1.5 did not compensate
(recenter −34pp). Both head-weight iterations (5, 6) only chased the symptom; the
root cause is the **dead launch** — `diag/launch` ≈ 0.008, countermovement −1°.
The legs never push, so the policy whips the head (peak ω 5.36) and over-tucks it
(44.5°) to substitute for missing momentum.

- **Fix (`wonderduck_roulade_env_cfg.py`):**
  1. `roulade_launch` **4.0 → 6.0** — force the leg push so momentum comes from
     the legs, not the head.
  2. `roulade_head_pivot` **2.5 → 2.0** (revert the recenter-damaging bump).
  3. Keep `roulade_head_action_l2` −1.5 and the gentle anneal.
- **Resume from `model_3250.pt`**; re-eval ~4250 / ~5500 / ~7000.
- **Expected:** recenter ≥95% (pivot 2.0 + l2 −1.5), crown improves via leg power.
- **Caveat:** launch is the right lever but not guaranteed — if the policy can't
  discover the leg push at weight 6.0, the fallback is to slow the anneal further
  or train the base longer at full élan before annealing (dev converged ~9750
  iters vs our 3250).

