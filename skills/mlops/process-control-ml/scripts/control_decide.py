#!/usr/bin/env python3
"""Turn a process-variable prediction into the next step's action, with hard safety limits,
and replay the decisions against what the controller actually did.

Two methods, chosen per unit after control_check.py:
- "model": the model's own action effect. The prediction already includes the actions taken;
  the effect of `u` for the next step is the model's prediction with this step's action set to
  u minus set to 0, in the current state. Inside the band: no action. Below it only actions
  with direction +1, above it only -1; the whole unit closest to the target wins, ties go
  to the smaller action.
- "habit": the controller's own habit table (mean action per variable bin over training
  steps it controlled), looked up at the predicted value: the same habit, reacting earlier.
  Use it when the learned effect is near zero, where "model" cannot size an action.

Safety, both methods: each action is capped (P95 of training steps where it ran, whole units);
one action per step; "fallback" (hand control back to the existing controller) with a reason
when the current value is missing, a guarded input is missing or outside the training
quantile range, or (habit) the predicted value falls in a bin the table does not have.
A habit table that applies a -1 action at a lower value than a +1 action is refused.

Library use (load by path, see SKILL.md) or CLI:
    python control_decide.py --model model.joblib --train train.parquet --test test.parquet \
        --spec spec.json --method model --target 7 --band 6.5 7.5 --out-config config.json \
        [--out-replay replay.json]
spec.json is the control_check.py spec plus optional "guard": [input columns to range-check]
and, for "habit", optional "controller": {"column": "mode", "value": "plc"} and
"exclude": [[start, end], ...] with a stated reason (time column: spec "time", default "time").
Habit actions are training means rounded to 0.1; round them to the actuator's resolution.

The config also records `operating_point`: where the existing controller kept the variable
(P5/P50/P95, share inside the band) and the median value at which each action ran. Compare the
agreed target with it before trusting a replay. A target outside the pv's guarded range (all
training rows, any controller: what the model has seen and decide() accepts) is refused.
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd

RANGE_QUANTILES = (0.005, 0.995)
CAP_QUANTILE = 0.95
BIN_MIN_ROWS = 100


def caps(train, spec):
    out = {}
    for action in spec["actions"]:
        ran = train.loc[train[action] > 0, action]
        out[action] = float(np.floor(ran.quantile(CAP_QUANTILE))) if len(ran) else 0.0
    return out


def input_ranges(train, columns):
    lo, hi = RANGE_QUANTILES
    return {c: [float(train[c].quantile(lo)), float(train[c].quantile(hi))] for c in columns}


def bin_center(values, width):
    return np.floor(np.asarray(values, float) / width) * width + width / 2


def controller_rows(train, spec):
    ctrl = spec.get("controller")
    return train[train[ctrl["column"]] == ctrl["value"]] if ctrl else train


def operating_point(train, spec, band=None):
    """Where the existing controller kept the variable and where each action ran: the reference
    to hold an agreed target against."""
    rows = controller_rows(train, spec)
    pv = rows[spec["pv"]].dropna()
    acted = {a: rows.loc[rows[a] > 0, spec["pv"]].dropna() for a in spec["actions"]}
    out = {"pv_p5_p50_p95": [float(v) for v in pv.quantile([0.05, 0.5, 0.95])] if len(pv) else None,
           "action_at_median": {a: float(v.median()) for a, v in acted.items() if len(v)}}
    if band is not None and len(pv):
        out["inside_band_share"] = float(pv.between(*band).mean())
    return out


def habit_table(train, spec, width, min_rows=BIN_MIN_ROWS):
    """Mean action per bin of the process variable, one action per bin (the largest)."""
    rows = controller_rows(train, spec)
    time = spec.get("time", "time")
    if spec.get("exclude") and time not in rows:
        raise ValueError(f"exclusions need the time column {time!r}")
    for start, end in spec.get("exclude", []):
        t = pd.to_datetime(rows[time])
        rows = rows[(t < pd.Timestamp(start)) | (t >= pd.Timestamp(end))]
    actions = list(spec["actions"])
    g = rows.groupby(bin_center(rows[spec["pv"]], width)).agg(
        n=(spec["pv"], "size"), **{a: (a, "mean") for a in actions})
    g = g[g["n"] >= min_rows]
    top = g[actions].idxmax(axis=1)
    for a in actions:
        g[a] = g[a].where(top == a, 0.0)
    up = g.index[(g[[a for a in actions if spec["actions"][a]["direction"] > 0]] > 0).any(axis=1)]
    down = g.index[(g[[a for a in actions if spec["actions"][a]["direction"] < 0]] > 0).any(axis=1)]
    if len(up) and len(down) and down.min() < up.max():
        raise ValueError(f"habit table lowers the value at {down.min()} but raises it at "
                         f"{up.max()}; find and exclude the odd period, or do not use this table")
    return {"width": width, "centers": g.index.tolist(), "rows": g["n"].astype(int).tolist(),
            "exclude": [[str(a), str(b)] for a, b in spec.get("exclude", [])],
            **{a: g[a].tolist() for a in actions}}


def make_config(train, spec, features, method, target=None, band=None, width=0.25):
    guard = [spec["pv"], *spec.get("guard", [])]
    missing = set(guard) - set(features)
    if missing:
        raise ValueError(f"guarded inputs are not model features: {sorted(missing)}")
    cfg = {"method": method, "pv": spec["pv"], "features": list(features),
           "actions": {a: {"direction": s["direction"], "sums": s.get("sums", [])}
                       for a, s in spec["actions"].items()},
           "caps": caps(train, spec), "ranges": input_ranges(train, guard),
           "operating_point": operating_point(train, spec, band if method == "model" else None)}
    if method == "model":
        if target is None or band is None or not band[0] <= target <= band[1]:
            raise ValueError("method 'model' needs a target inside the band")
        # all training rows, the same range decide() falls back on: what the model has seen
        low, high = cfg["ranges"][spec["pv"]]
        if not low <= target <= high:
            raise ValueError(f"target {target} is outside the range the unit ran in "
                             f"({low:.3g} to {high:.3g}): the model has not seen it and every "
                             "step there would fall back; confirm where the target is measured")
        cfg.update(target=float(target), band=[float(band[0]), float(band[1])])
    elif method == "habit":
        cfg["table"] = habit_table(train, spec, width)
    else:
        raise ValueError(f"unknown method {method!r}")
    return cfg


def set_action(x, action, value, cfg):
    x = x.copy()
    for col in cfg["actions"][action]["sums"]:
        x[col] = (x[col] - x[action] + value).clip(lower=0)
    x[action] = float(value)
    return x


def model_actions(predict_change, x, pred, cfg):
    low, high = cfg["band"]
    best_gap = np.abs(pred - cfg["target"])
    best = {a: np.zeros(len(x)) for a in cfg["actions"]}
    for action, a in cfg["actions"].items():
        rows = pred < low if a["direction"] > 0 else pred > high
        if not rows.any() or cfg["caps"][action] <= 0:
            continue
        sub = x[rows]
        zero = predict_change(set_action(sub, action, 0, cfg))
        idx = np.flatnonzero(rows)
        for units in range(1, int(cfg["caps"][action]) + 1):
            gap = np.abs(pred[rows] + predict_change(set_action(sub, action, units, cfg)) - zero
                         - cfg["target"])
            better = gap < best_gap[idx] - 1e-12  # strict: ties keep the smaller action
            for other in best:
                best[other][idx[better]] = 0.0
            best[action][idx[better]] = units
            best_gap[idx[better]] = gap[better]
    return best


def habit_actions(pred, cfg):
    """The bin's own row; never interpolated across a missing bin."""
    t = cfg["table"]
    row = pd.Series(range(len(t["centers"])), index=np.round(t["centers"], 9)) \
        .reindex(np.round(bin_center(pred, t["width"]), 9)).to_numpy()
    found = ~np.isnan(row)
    idx = np.where(found, row, 0).astype(int)
    return {a: np.where(found, np.asarray(t[a])[idx], 0.0).clip(0, cfg["caps"][a]).round(1)
            for a in cfg["actions"]}


def fallback_reasons(x, pred, cfg):
    reason = pd.Series("", index=x.index)

    def add(mask, text):
        reason.loc[np.asarray(mask) & (reason == "").to_numpy()] = text

    add(x[cfg["pv"]].isna(), f"{cfg['pv']}_invalid")
    add(~np.isfinite(pred), "prediction_invalid")  # a broken model must not read as "no action"
    for col, (low, high) in cfg["ranges"].items():
        add(x[col].isna(), f"{col}_missing")
        add((x[col] < low) | (x[col] > high), f"{col}_out_of_range")
    if cfg["method"] == "habit":
        t = cfg["table"]
        add(~np.isin(np.round(bin_center(pred, t["width"]), 9), np.round(t["centers"], 9)),
            "predicted_value_not_in_table")
    return reason


def decide(predict_change, x, cfg):
    """One row per step: the predicted value, each action for the next step, fallback, reason.
    predict_change(frame) may return an array or a Series; its index is ignored."""
    def predict(frame):
        return np.asarray(predict_change(frame), float)

    x = x[cfg["features"]]
    pred = x[cfg["pv"]].to_numpy(float) + predict(x)
    acts = (model_actions(predict, x, pred, cfg) if cfg["method"] == "model"
            else habit_actions(pred, cfg))
    reason = fallback_reasons(x, pred, cfg)
    fallback = (reason != "").to_numpy()
    out = pd.DataFrame({"predicted": pred}, index=x.index)
    for a, v in acts.items():
        out[a] = np.where(fallback, 0.0, v)
    out["fallback"], out["reason"] = fallback, reason.to_numpy()
    return out


def replay(frame, decisions, actions, step="1min", time="time", by=None):
    """Recommended action for step t+1 vs what was done at t+1, for one unit (one row per time).
    It cannot show that following the recommendation is better: the recorded values followed
    the recorded actions. `decisions` must be in the same row order as `frame`."""
    times = pd.to_datetime(frame[time])
    if not times.is_unique:
        raise ValueError("replay one unit at a time: the time column has repeated values")
    done = frame.set_index(times)[list(actions)]
    nxt = done.reindex(times + pd.Timedelta(step)).to_numpy()
    d = decisions.reset_index(drop=True).copy()
    for i, a in enumerate(actions):
        d[f"actual_{a}"] = nxt[:, i]
    groups = {"all": np.ones(len(d), bool)}
    if by:
        groups.update({str(v): (frame[by] == v).to_numpy() for v in frame[by].dropna().unique()})

    def label(cols):
        names = np.array(list(actions))
        on = np.column_stack([cols[c].to_numpy() > 0 for c in cols])
        return np.where(on.sum(axis=1) > 1, "several",
                        np.where(on.any(axis=1), names[on.argmax(axis=1)], "none"))

    out = {}
    for name, mask in groups.items():
        part = d[mask]
        known = part[~part["fallback"] & part[[f"actual_{a}" for a in actions]].notna().all(axis=1)]
        row = {"steps": int(len(part)),
               "fallback_share": round(float(part["fallback"].mean()), 4) if len(part) else None,
               "fallback_reasons": {k: int(v) for k, v in
                                    part.loc[part["fallback"], "reason"].value_counts().items()},
               "compared_steps": int(len(known))}
        if len(known):
            for a in actions:
                row[f"{a}_mean_recommended"] = float(known[a].mean())
                row[f"{a}_mean_actual"] = float(known[f"actual_{a}"].mean())
                row[f"{a}_share_recommended"] = float((known[a] > 0).mean())
                row[f"{a}_share_actual"] = float((known[f"actual_{a}"] > 0).mean())
            rec = label(known[list(actions)])
            act = label(known[[f"actual_{a}" for a in actions]].set_axis(list(actions), axis=1))
            row["action_agreement"] = float((rec == act).mean())
        out[name] = row
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="joblib file with a .predict(frame) model")
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True, help="rows to decide on and replay")
    p.add_argument("--spec", required=True)
    p.add_argument("--method", choices=["model", "habit"], required=True)
    p.add_argument("--target", type=float)
    p.add_argument("--band", type=float, nargs=2)
    p.add_argument("--bin-width", type=float, default=0.25)
    p.add_argument("--step", default="1min")
    p.add_argument("--by", help="column to split the replay by, e.g. the controller mode")
    p.add_argument("--out-config", required=True)
    p.add_argument("--out-replay")
    args = p.parse_args(argv)
    import joblib
    model = joblib.load(args.model)  # only load model files you trust: joblib runs pickle
    features = next(list(getattr(model, a)) for a in ("feature_names_in_", "feature_name_")
                    if hasattr(model, a))

    def read(path):
        return pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)

    train, test = read(args.train), read(args.test)
    for frame in (train, test):
        if "time" in frame:
            frame["time"] = pd.to_datetime(frame["time"])
    spec = json.loads(open(args.spec, encoding="utf-8").read())
    cfg = make_config(train, spec, features, args.method, args.target, args.band, args.bin_width)
    open(args.out_config, "w", encoding="utf-8").write(json.dumps(cfg, indent=1, allow_nan=False))
    print("existing controller:", json.dumps(cfg["operating_point"]), file=sys.stderr)
    decisions = decide(lambda f: model.predict(f[features]), test, cfg)
    result = replay(test, decisions, list(spec["actions"]), args.step, by=args.by)
    text = json.dumps(result, indent=1)
    if args.out_replay:
        open(args.out_replay, "w", encoding="utf-8").write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
