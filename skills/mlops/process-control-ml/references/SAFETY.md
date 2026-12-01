# Safety limits, fallback and delivery checks

Every rule here is enforced in `scripts/control_decide.py` or `scripts/control_package.py`
unless marked "site". Each exists because the original project hit the failure it prevents.

## Limits on the action

- **Cap per step** at the P95 of training steps where the action ran (whole units). The model
  has not seen larger actions often enough to predict their effect.
- **One action per step.** Never base and acid together; the habit table keeps the larger one.
- **Direction by band** (method `model`): below the band only actions that raise the variable,
  above it only actions that lower it, inside it nothing.
- **Ties go to the smaller action.**

## Fall back to the existing controller

`decide()` returns `fallback=True` and a reason, with all actions 0, when:

- the current value is missing (the feature builder sets it missing when the sensor is out of
  physical range, frozen, or has too few valid seconds in the step);
- a guarded input (`spec["guard"]`, plus the variable itself) is missing or outside the training
  0.5%-99.5% range;
- (habit) the predicted value falls in a bin the table does not have.

The live feature function must also refuse a raw window that is too short, so a missing history
cannot turn into silent NaN lags (site code raises, the caller keeps the existing controller).
The fallback share in a replay is a lower bound when the evaluation set dropped steps whose
current value was invalid.

## Habit tables

- Bins need a minimum number of training steps under the existing controller (100 by default).
- **No interpolation across missing bins.** In the original project, interpolating across a gap
  between two odd low-pH bins and the normal range recommended near full-minute acid dosing at
  pH 2-3.
- **Refuse a table that lowers the value at a lower level than it raises it** (acid below base).
  When it happens, find the period that causes it. If there is evidence it was abnormal
  (start-up, stuck valve), exclude it with `spec["exclude"]` and write the evidence next to it.
- Compare the controller's behaviour in the training and test periods. If the controller dosed
  far less in the test period, the table recommends the old habit; report that.

## Replay

- Recommended action at step t is compared with the action actually taken at t+1.
- It shows plausibility only: totals, timing, agreement, fallback. It cannot show the outcome of
  following the recommendation.
- Report the ratio of recommended to actual totals per action and mode. Several times more is a
  sign the learned effect is too small and the search runs to the cap.

## Delivery checklist

- [ ] Live features reproduce training features on sampled steps (`consistency()`, 100%).
- [ ] Model reloads in an isolated interpreter with identical outputs (`log_control_model()`),
      and the logged `requirements.txt` pins the model library.
- [ ] Decision config (caps, ranges, band or table, table exclusions) is logged with the model;
      the reasons for exclusions are in the report.
- [ ] Habit actions rounded to the actuator's resolution (they are means, to 0.1).
- [ ] Targets, bands and action limits confirmed per unit with the site before building, not
      inferred from history, and checked against `operating_point` in the config.
- [ ] Report states: what replay cannot show, known red flags, per-mode results.
- [ ] Site: wiring to the controller, valve minimum on-time for fractional actions, behaviour on
      communication loss, who can switch the model off.
- [ ] Nothing in the package writes to a controller or database.
