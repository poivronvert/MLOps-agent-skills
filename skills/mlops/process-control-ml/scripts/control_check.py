#!/usr/bin/env python3
"""Check that a model of a controlled process variable learned the action effects the
physics or chemistry requires, before anyone uses it to choose actions.

The model predicts the change of the process variable (target - pv) over the horizon.
History is closed loop (the controller acts because the variable moved), so a model can
fit well and still learn an action effect that is zero or backwards. This check measures:
- violation: share of rows where raising this step's action moves the prediction the wrong way;
- effect: mean predicted change when this step's action goes from 0 to its P95;
- direction agreement: at steps where an action starts or stops, share where the predicted
  change has the same sign as the real one.

Library use (load by path, see SKILL.md) or CLI:
    python control_check.py --model model.joblib --train train.parquet --test test.parquet \
        --spec spec.json [--out result.json]

spec.json, one entry per action column (the action taken in the current step):
    {"pv": "ph", "target": "target",
     "actions": {"naoh": {"direction": 1, "lag1": "naoh_lag1", "sums": ["naoh_sum10"],
                          "constrain": ["naoh_lag2"]},
                 "hcl": {"direction": -1, "lag1": "hcl_lag1", "sums": ["hcl_sum10"]}}}
`sums` are rolling sums that include the current step (kept consistent when the action is
changed); `lag1` is the previous step's action (for start/stop events); `constrain` lists
other features that get the same monotone direction.
"""

import argparse
import json
import sys

import numpy as np

# Example thresholds from one project; choose your own and write them down before testing.
DIRECTION_SHARE, MAX_VIOLATION, MIN_EVENTS, MIN_ROWS = 0.70, 0.05, 200, 1000


def constrained_columns(spec):
    """{feature: +1/-1} for every action-derived feature."""
    out = {}
    for action, a in spec["actions"].items():
        for col in [action, a.get("lag1"), *a.get("sums", []), *a.get("constrain", [])]:
            if col:
                out[col] = a["direction"]
    return out


def monotone_constraints(features, spec):
    """LightGBM `monotone_constraints` list in feature order."""
    directions = constrained_columns(spec)
    return [directions.get(c, 0) for c in features]


def set_action(x, action, value, spec):
    """The same state with this step's action set to `value` (rolling sums kept consistent)."""
    x = x.copy()
    for col in spec["actions"][action].get("sums", []):
        x[col] = (x[col] - x[action] + value).clip(lower=0)
    x[action] = float(value)
    return x


def action_p95(train, action):
    nonzero = train.loc[train[action] > 0, action]
    return float(nonzero.quantile(0.95)) if len(nonzero) else 0.0


def violation_and_effect(predict_change, frame, action, top, spec, points=7):
    preds = np.vstack([predict_change(set_action(frame, action, v, spec))
                       for v in np.linspace(0, top, points)])
    steps = np.diff(preds, axis=0)
    wrong = steps < -1e-9 if spec["actions"][action]["direction"] > 0 else steps > 1e-9
    return float(wrong.any(axis=0).mean()), float(np.mean(preds[-1] - preds[0]))


def control_check(predict_change, train, test, spec, direction_share=DIRECTION_SHARE,
                  max_violation=MAX_VIOLATION, min_events=MIN_EVENTS, min_rows=MIN_ROWS):
    """predict_change(frame) -> predicted change per row. Train only sets each action's P95."""
    pv, target = spec["pv"], spec.get("target", "target")
    out = {"actions": {}}
    for action in spec["actions"]:
        top = action_p95(train, action)
        violation, effect = (violation_and_effect(predict_change, test, action, top, spec)
                             if top > 0 else (None, None))
        out["actions"][action] = {"p95": top, "violation": violation, "effect_at_p95": effect}
    change = np.zeros(len(test), bool)
    for action, a in spec["actions"].items():
        if a.get("lag1"):  # the previous step must exist, or every step after a gap is a start
            lag = test[a["lag1"]]
            change |= (((test[action] > 0) != (lag > 0)) & lag.notna()).to_numpy()
    real = (test[target] - test[pv]).to_numpy()
    agree = np.sign(predict_change(test)) == np.sign(real)
    out["events"] = int(change.sum())
    out["direction_agreement"] = float(agree[change].mean()) if change.any() else None
    out["rows"] = len(test)
    out["judgeable"] = len(test) >= min_rows and out["events"] >= min_events
    violations = [a["violation"] for a in out["actions"].values() if a["violation"] is not None]
    out["passed"] = bool(out["judgeable"] and all(v <= max_violation for v in violations)
                         and out["direction_agreement"] >= direction_share)
    out["thresholds"] = {"direction_share": direction_share, "max_violation": max_violation,
                         "min_events": min_events, "min_rows": min_rows}
    return out


def model_features(model):
    for attr in ("feature_names_in_", "feature_name_"):
        if hasattr(model, attr):
            return list(getattr(model, attr))
    raise SystemExit("cannot read the model's feature names; use the library function")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="joblib file with a .predict(frame) model")
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--out")
    args = p.parse_args(argv)
    import joblib
    import pandas as pd
    model = joblib.load(args.model)  # only load model files you trust: joblib runs pickle
    features = model_features(model)
    spec = json.loads(open(args.spec, encoding="utf-8").read())
    def read(path):
        return pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)

    result = control_check(lambda f: model.predict(f[features]), read(args.train),
                           read(args.test), spec)
    text = json.dumps(result, indent=1)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text)
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
