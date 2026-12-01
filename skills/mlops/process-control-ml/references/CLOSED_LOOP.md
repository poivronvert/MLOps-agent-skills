# Closed-loop history: why it misleads and what to do

## The trap

The controller doses because the variable moved. In a pH tank under a PLC: pH drops, the PLC
opens the base valve, pH recovers a minute later. In the history, base dosing goes with **low**
pH. A model that predicts the next pH from the current dose sees "dosing happens when pH is low
and about to move" and can learn:

- an effect near zero (the dose explains nothing the current pH and its trend do not already),
- or the wrong sign (dose minutes are the minutes where pH keeps falling for a while).

Accuracy does not reveal this. In the original project every tank beat persistence; one tank
still learned dosing effects of about 0.01 pH, and before constraints another learned that base
lowers pH.

## How to see it

1. **Constrain, then measure the size.** Monotone constraints remove the wrong sign but not the
   near-zero effect. `control_check.py` reports the mean predicted change from no action to the
   P95 action. Compare it with what the process can plausibly do (a titration curve, a jar test,
   an operator's rule of thumb).
2. **Direction at action starts and stops.** When dosing starts or stops, does the predicted
   change have the sign of the real change? This uses the moments where the action changed,
   not the many steps where nothing happened.
3. **Too few events is its own answer.** A tank where the controller rarely acts gives too few
   starts and stops to judge (the original project had one at 96 events against a bar of 200).
   Report "not judgeable", and do not size actions from that model.
4. **Per control mode.** If a second controller (an existing AI) ran part of the time, split the
   accuracy by mode. A model trained mostly on PLC history can lose to persistence in AI minutes.

## What helps

- **Monotone constraints** on every action-derived feature (current, lags, rolling sums).
- **Variation not triggered by the variable**: timer pulses, a period where a second system's
  commands did not match the valve, maintenance, step tests the site already did. These are the
  only stretches where the action is not a reaction; look for them before modelling.
- **The controller's habit table** when the effect cannot be sized (see `control_decide.py`,
  method `habit`): it reuses what the controller did at each value and only moves it earlier.
  It will not save much reagent, but it does not invent an effect either.
- **Feedforward on what drives the load** (inflow, inlet concentration): dosing in proportion to
  load is the most cited low-risk improvement in pH practice, and it does not depend on the
  confounded feedback history.

## What practitioners and published cases do

- pH control experts put equipment first: dosing injection delay, valve resolution, mixing,
  number of stages, probe maintenance; then flow-proportional feedforward with a small feedback
  trim. Titration curves are part of design, not something estimated from history.
  [Control Global checklist](https://www.controlglobal.com/home/blog/11339162/checklist-for-ph-control-tips),
  [Chemical Processing](https://www.chemicalprocessing.com/automation/control-systems/article/11325374/improve-ph-control-chemical-processing)
- A vendor case at a semiconductor fab predicts water quality a few minutes ahead from existing
  historian data and converts it to a dose; rollout went background mode, then recommendations
  into the PLC, then closed loop after authorisation, with automatic return to the original PLC
  when the prediction fails. Savings claimed by the vendor, not independently verified.
  [Utitech case](https://contents.utitech.com.tw/utitech_blog/success-story-taiwan-semiconductor-ai-wastewater-chemical-dosing-system)
- Utilities report building operator trust with ML recommendations before granting control.
  [WWD](https://www.wwdmag.com/collection-systems/article/55374932/operators-are-building-trust-in-machine-learning-recommendations-at-wastewater-plants)
- A study on real neutraliser data reached moderate accuracy and did not quantify savings.
  [WashU](https://profiles.wustl.edu/en/publications/data-driven-prediction-of-neutralizer-ph-and-valve-position-towar/)
- A vendor reports large reagent savings from an added sensor for feedback, not from ML.
  [Kurita](https://kcr.kurita.co.jp/products/recommend/025.html)

None of these sources describes how it handled the closed-loop confounding above. Treat it as
an open problem you must check for in every project, not as solved practice.
