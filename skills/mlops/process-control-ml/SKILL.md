---
name: process-control-ml
description: >
  Build ML for industrial process control from historian data, where an existing controller
  (PLC, DCS, rule or AI system) acts because the measured variable moved: pH dosing,
  temperature, level, pressure, chemical feed. Covers agreeing targets and limits with the user
  and checking them against where the controller actually ran, diagnosing closed-loop data
  (who was in control, actuator encoding, pulse dosing, frozen sensors), point-in-time datasets
  that exclude future actions, predicting the variable a few minutes ahead against a
  persistence baseline, monotone action constraints, checking the learned action effect and direction, choosing
  between model inversion and the controller's own habit table, hard safety limits with
  fallback to the existing controller, offline replay and its limits, and packaging the
  decision as an MLflow pyfunc with live-feature consistency and clean-interpreter reload
  checks. Use when turning sensor history into dosing or setpoint recommendations, or when a
  process model fits well but its action effect looks wrong.
license: Apache-2.0
metadata:
  author: mlops-skills
  version: "1.0"
  category: mlops
---

# Process Control ML

## Overview

A plant historian records a process variable (pH, temperature, level) and the actions a
controller took on it. The controller acted **because** the variable moved, so in the history
actions and the variable are confounded. A model can predict the variable well and still learn
that dosing base does nothing, or lowers pH. This skill is the workflow and the checks that keep
such a model from choosing actions on its own wrong physics.

The workflow, scripts and thresholds come from one delivered project (pH dosing of three
wastewater tanks from about two months of 1-second historian data). Treat the thresholds as that
project's choices, not as general rules, and write your own down before you look at test data.

## When to Use This Skill

- Predict a controlled variable minutes ahead from sensor history and turn it into an action
  (dose seconds, valve position, setpoint offset).
- A process model has good accuracy but its action effect is near zero or has the wrong sign.
- Compare an ML controller with the existing PLC or AI controller from history alone.
- Package a control decision for a site with fallback to the existing controller.

Not for: tuning PID loops, training a policy in a simulator (no simulator here), or deploying
and writing to a live controller. This skill stops at a tested, packaged decision; wiring it to
the PLC, valve minimum on-times and communication loss are the site's job.

## Step-by-Step Instructions

### 1. Agree the settings with the user before building

Ask these in one go, before any modelling. They are the site's decisions: do not infer them
from history or fill them with plausible defaults.

- **Target and acceptable band per unit, and where it is measured** (the unit's own probe or the
  outlet). Units in one plant run at very different setpoints; one band for all is wrong.
- **Hard limits on the action**: maximum per step, equipment limits (pump capacity, valve
  minimum on-time), reagent limits. The training P95 cap (step 7) is a default under these, not a
  replacement for them.
- **Which units are in scope** and what the site does when the model hands control back.

Decide these yourself and tell the user: horizon and decision step (match the existing system if
there is one), fallback rules, learner and thresholds.

Then hold the agreed values against history (`control_decide.operating_point()`; also stored in
the decision config):

- Where the existing controller kept the variable (P5 / median / P95), the share of time inside
  the agreed band, and the value at which each action usually ran.
- **Target outside the range the unit ran in** (all training rows, any controller): the model
  has never seen it and cannot steer there; `make_config` refuses it. A value no unit in the data ever reached is a reason to ask
  where it is measured (people misremember setpoints), not something to model.
- **Target inside the range but away from where the controller ran**: recommendations will differ
  from the controller's habit by design. Show the gap to the user and confirm the target. In the
  original project a provisional target of 7.0 sat above the PLC's operating point (median 6.5 in
  one period), which made the gap a tempting explanation for recommending about three times the
  base actually used; split by control mode, the ratio was largest where the variable already sat
  closest to the target, so the gap did not explain it. Check an explanation per mode before
  repeating it.

### 2. Diagnose the history before modelling

Do these first; every one changed a decision in the original project.

- **Who was in control, step by step.** PLC, an existing AI, manual, mixed. Label each step's
  mode from the control or authority table, and only call a step "PLC" or "AI" when the whole
  prediction window had that mode.
- **Actuator encoding.** Check what open means (a valve can be 0 = open) and require the feed
  pump to be running. Verify with the dose events against the variable, not with the column name.
- **How the controller acts.** Share of steps with any action, pulse length, whether pulses come
  on a timer. Pulse dosing (1-2 s per minute) makes "the action changed by 20 s" a useless event
  definition; use starts and stops.
- **Sensor validity, judged from the past only.** Missing, outside physical limits, frozen.
  Mark a value frozen only once it has been unchanged for N seconds **up to now**; marking the
  whole run uses readings after the decision (look-ahead).
- **The existing system's own target definition.** If you compare with an existing model, check
  how its "measured after" value is defined; it may not match yours.

### 3. Build a point-in-time dataset

- One row per decision step. Features use only data at or before the decision time.
- **Never use future actions as features.** The controller's next action reacts to the next
  value, which leaks the target.
- Target: the variable at the horizon (for example the mean of minute m+2). Model the change
  (target - current value); the persistence baseline ("no change") is the bar to beat.
- Split by date: train, validation, test. Use the model-training skill's
  `check_split_leakage.py` with a label window equal to the horizon plus one step.

### 4. Train with physics on the action features

- Use a learner that takes monotone constraints (LightGBM, XGBoost). Constrain every
  action-derived feature (current step, lags, rolling sums) to its known direction:
  `control_check.monotone_constraints(features, spec)`.
- Select on validation MAE among constrained models only. Unconstrained models may be reported,
  not chosen.
- Report the test against persistence with a block bootstrap interval over whole hours (paired
  absolute error difference); "beats persistence" means the interval's upper bound is below 0.
  Report per control mode as well: a model can beat persistence overall and lose in AI minutes.

### 5. Check the learned control behaviour

```bash
python scripts/control_check.py --model model.joblib --train train.parquet \
    --test test.parquet --spec spec.json --out control_check.json
```

Per action: the violation share (raising this step's action moves the prediction the wrong way)
and the effect at P95 (mean predicted change from 0 to the P95 action). Plus the direction
agreement at action starts and stops. Too few events or rows gives **not judgeable**, which is a
result, not a failure to hide. Constraints guarantee the sign, not the size: an effect near zero
passes the violation check and still cannot size an action.

### 6. Choose how to turn the prediction into an action

| What the check shows | Method in `control_decide.py` |
|---|---|
| Effect has the right sign and a usable size, direction check passes | `model`: search whole action units so the predicted value lands closest to the target; inside the band do nothing |
| Effect near zero, or the direction check fails or is not judgeable | `habit`: the controller's own mean action per value bin, looked up at the **predicted** value (the same habit, reacting earlier) |

```bash
python scripts/control_decide.py --model model.joblib --train train.parquet --test test.parquet \
    --spec spec.json --method model --target 7 --band 6.5 7.5 \
    --out-config config.json --out-replay replay.json --by mode
```

Use the targets and bands agreed in step 1, per unit. Units in one plant can run at very
different setpoints (one tank in the original project ran near pH 4); never apply one band to
all of them from a spreadsheet.

### 7. Safety limits (built into `decide()`)

See [references/SAFETY.md](references/SAFETY.md). In short: cap each action at the training P95,
one action per step, fall back to the existing controller with a reason on any invalid or
unfamiliar input, never interpolate a habit table across missing bins, and refuse a table that
adds acid at a lower pH than it adds base. Excluding odd periods from a table needs evidence
(dates, what happened) written next to the exclusion.

### 8. Replay offline, and say what it cannot show

`replay()` compares each recommended action with what was actually done in the next step:
mean action, share of steps with an action, action agreement, fallback share and reasons, per
control mode. It **cannot** show that following the recommendation is better: the recorded
values followed the recorded actions. Report also that the fallback share is a lower bound when
the dataset already dropped steps with an invalid current value.

Red flags to report, not to tune away: recommended totals several times the actual (compare the
target with the operating point from step 1 per control mode; a learned effect that is too small
also makes the search run to the cap), a habit table built from a period
whose controller behaved differently from the test period, and high fallback in one mode.

### 9. Package and check it reloads

- The live feature code must be the training feature code, called on a window of raw data.
  Check it with `control_package.consistency(rebuild, dataset, features)` on sampled rows; aim
  for 100% identical. Make the live function refuse windows shorter than the longest lag plus
  any sensor-validity history, instead of returning NaN features the model accepts silently.
- `control_package.log_control_model()` logs the model, the decision config and the code as an
  MLflow pyfunc, then reloads it in an isolated interpreter (`python -I`, empty working folder)
  and compares outputs. That catches missing code paths and artifacts; it runs in the same
  environment, so also read the logged `requirements.txt` (your model library, e.g. lightgbm,
  must be pinned) or pass `pip_requirements`, and record the Python version for the site.
- Importing `control_package.py` sets `MLFLOW_DISABLE_TELEMETRY` and `DO_NOT_TRACK` for the
  process unless already set; process data is often confidential. Logging uploads the input
  example rows: use rows you may store on that server.

## Scripts

All scripts work as libraries (load by path, as in `tests/skill_scripts/test_process_control.py`)
and as CLIs; run them with the Python environment of the project. numpy and pandas are needed;
joblib and scikit-learn for the CLIs; mlflow only for packaging; lightgbm only for your model.

- `scripts/control_check.py` - monotone constraint list, action effect and violation, direction
  agreement at action starts and stops, judgeable/passed.
- `scripts/control_decide.py` - decision config (caps, input ranges, target band or habit table),
  `decide()` with fallback reasons, `replay()` against the next step.
- `scripts/control_package.py` - `ControlModel` pyfunc, `log_control_model()` with the isolated
  reload check, `consistency()` for live versus training features.

The spec shared by the scripts:

```json
{"pv": "ph", "target": "target", "guard": ["inflow", "upstream_ph"],
 "controller": {"column": "mode", "value": "plc"},
 "actions": {"naoh": {"direction": 1, "lag1": "naoh_lag1", "sums": ["naoh_sum10"],
                      "constrain": ["naoh_lag2", "naoh_lag3"]},
             "hcl": {"direction": -1, "lag1": "hcl_lag1", "sums": ["hcl_sum10"]}}}
```

## Best Practices

- Check equipment before algorithms: injection delay, valve resolution, mixing, probe care.
  Flow-proportional (feedforward) dosing is the most cited low-risk improvement.
- Write thresholds, target bands and the test protocol down before reading the test split; if
  you must rerun on it, say so in the report next to the results.
- Every number in a report should be generated from result files, so a rerun cannot leave stale
  numbers in the text.
- Keep the existing controller in charge whenever the model is unsure; a fallback rate is a
  feature, not an embarrassment.

## References

- [references/CLOSED_LOOP.md](references/CLOSED_LOOP.md) - why closed-loop history misleads,
  how to see it, what practitioners and published cases do.
- [references/SAFETY.md](references/SAFETY.md) - caps, fallback, habit-table guards, replay
  limits, delivery checklist.

## Related skills

**Upstream:** [data-validation](../data-validation/SKILL.md) (sensor checks) ·
[feature-engineering](../feature-engineering/SKILL.md) (point-in-time features) ·
[model-training](../model-training/SKILL.md) (temporal splits, leakage checks, execution records)
· **Downstream:** [model-registry](../model-registry/SKILL.md) ·
[model-monitoring](../model-monitoring/SKILL.md) (fallback rate and drift after delivery)

**See also:** [ml-testing](../ml-testing/SKILL.md) (directional tests) ·
[model-serving](../model-serving/SKILL.md)
