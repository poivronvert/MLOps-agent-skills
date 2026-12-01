"""Behavior of process-control-ml/scripts on synthetic closed-loop data."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "skills/mlops/process-control-ml/scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check, decide_mod = load("control_check"), load("control_decide")

SPEC = {"pv": "ph", "target": "target", "guard": ["flow"],
        "actions": {"base": {"direction": 1, "lag1": "base_lag1", "sums": ["base_sum10"]},
                    "acid": {"direction": -1, "lag1": "acid_lag1", "sums": ["acid_sum10"]}}}
FEATURES = ["ph", "base", "base_lag1", "base_sum10", "acid", "acid_lag1", "acid_sum10", "flow"]


def frame(n=400, seed=0, k=0.01, noise=0.0):
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=n, freq="1min"),
                      "ph": 7 + rng.normal(0, 0.3, n), "flow": rng.uniform(1, 3, n),
                      "base": rng.choice([0, 0, 30, 60], n).astype(float),
                      "acid": rng.choice([0, 0, 0, 20], n).astype(float)})
    for a in ("base", "acid"):
        f[f"{a}_lag1"] = f[a].shift(1).fillna(0)
        f[f"{a}_sum10"] = f[a].rolling(10, min_periods=1).sum()
    f["target"] = f["ph"] + k * (f["base"] - f["acid"]) + rng.normal(0, noise, n)
    f["mode"] = "plc"
    return f


def linear(k_base=0.01, k_acid=0.01):
    return lambda x: k_base * x["base"].to_numpy() - k_acid * x["acid"].to_numpy()


# control_check ---------------------------------------------------------------------------

def test_right_direction_passes_and_backwards_fails():
    f = frame()
    good = check.control_check(linear(), f, f, SPEC, min_events=10, min_rows=100)
    assert good["passed"] and good["direction_agreement"] == 1.0
    assert good["actions"]["base"]["violation"] == 0 and good["actions"]["base"]["effect_at_p95"] > 0
    bad = check.control_check(linear(-0.01, -0.01), f, f, SPEC, min_events=10, min_rows=100)
    assert not bad["passed"] and bad["actions"]["acid"]["violation"] == 1


def test_too_few_events_is_not_judgeable_and_gaps_are_not_events():
    f = frame()
    assert not check.control_check(linear(), f, f, SPEC)["judgeable"]  # default 200 / 1000
    before = check.control_check(linear(), f, f, SPEC, min_events=0, min_rows=0)["events"]
    f.loc[50, ["base_lag1", "acid_lag1"]] = np.nan  # the step before is missing
    f.loc[50, "base"] = 30.0
    after = check.control_check(linear(), f, f, SPEC, min_events=0, min_rows=0)["events"]
    f.loc[50, ["base_lag1", "acid_lag1"]] = 0.0
    assert check.control_check(linear(), f, f, SPEC, min_events=0, min_rows=0)["events"] == after + 1
    assert before >= after


def test_monotone_constraints_and_set_action():
    assert check.monotone_constraints(["flow", "acid_sum10", "base"], SPEC) == [0, -1, 1]
    x = pd.DataFrame({"base": [2.0], "base_sum10": [5.0], "acid": [0.0], "acid_sum10": [0.0]})
    y = check.set_action(x, "base", 7, SPEC)
    assert y.loc[0, "base_sum10"] == 10.0 and x.loc[0, "base"] == 2.0


def test_constrained_lightgbm_keeps_direction_on_backwards_history():
    lgb = pytest.importorskip("lightgbm")
    f = frame(n=2000)
    f["target"] = f["ph"] - 0.01 * f["base"] + 0.01 * f["acid"]  # closed loop says the opposite
    model = lgb.LGBMRegressor(n_estimators=100, num_leaves=15, verbose=-1, random_state=0,
                              monotone_constraints=check.monotone_constraints(FEATURES, SPEC))
    model.fit(f[FEATURES], f["target"] - f["ph"])
    out = check.control_check(lambda x: model.predict(x[FEATURES]), f, f, SPEC, min_events=0,
                              min_rows=0)
    assert out["actions"]["base"]["violation"] == 0 and out["actions"]["acid"]["violation"] == 0


def test_check_cli(tmp_path):
    joblib = pytest.importorskip("joblib")
    from sklearn.linear_model import LinearRegression
    f = frame()
    model = LinearRegression().fit(f[FEATURES], f["target"] - f["ph"])
    joblib.dump(model, tmp_path / "m.joblib")
    f.to_csv(tmp_path / "f.csv", index=False)
    (tmp_path / "spec.json").write_text(json.dumps(SPEC))
    args = ["--model", str(tmp_path / "m.joblib"), "--train", str(tmp_path / "f.csv"),
            "--test", str(tmp_path / "f.csv"), "--spec", str(tmp_path / "spec.json")]
    assert check.main(args) == 1  # 400 rows < 1000: not judgeable, so not passed


# control_decide ----------------------------------------------------------------------------

def rows(ph, flow=2.0):
    ph = np.atleast_1d(np.asarray(ph, float))
    return pd.DataFrame({c: 0.0 for c in FEATURES} | {"ph": ph, "flow": flow})


def model_cfg():
    return {"method": "model", "pv": "ph", "features": FEATURES,
            "actions": {"base": {"direction": 1, "sums": ["base_sum10"]},
                        "acid": {"direction": -1, "sums": ["acid_sum10"]}},
            "caps": {"base": 10.0, "acid": 5.0}, "ranges": {"ph": [2, 12], "flow": [0, 5]},
            "target": 7.0, "band": [6.5, 7.5]}


def test_model_method_band_direction_caps_and_ties():
    out = decide_mod.decide(linear(0.02, 0.05), rows([7.0, 6.0, 8.0]), model_cfg())
    assert out.loc[0, ["base", "acid"]].tolist() == [0, 0]
    assert out.loc[1, "base"] == 10 and out.loc[1, "acid"] == 0  # +0.2 at most: the cap
    assert out.loc[2, "acid"] == 5 and out.loc[2, "base"] == 0
    assert decide_mod.decide(linear(0.2), rows(6.25), model_cfg()).loc[0, "base"] == 4  # 7.05
    assert decide_mod.decide(linear(0.25), rows(6.375), model_cfg()).loc[0, "base"] == 2  # tie


def test_fallback_reasons():
    x = rows([np.nan, 6.0, 6.0, 6.0])
    x.loc[2, "flow"], x.loc[3, "flow"] = 9.0, np.nan
    out = decide_mod.decide(linear(), x, model_cfg())
    assert out["reason"].tolist() == ["ph_invalid", "", "flow_out_of_range", "flow_missing"]
    assert (out.loc[out["fallback"], ["base", "acid"]] == 0).all().all()


def test_invalid_prediction_falls_back_and_series_output_is_accepted():
    out = decide_mod.decide(lambda x: np.full(len(x), np.nan), rows([6.0, 7.0]), model_cfg())
    assert out["fallback"].all() and (out["reason"] == "prediction_invalid").all()
    x = rows([6.0, 6.0, 8.0, 7.0]).set_axis([10, 10, 11, 12])  # duplicated, non-default index

    def as_series(f):
        return pd.Series(linear(0.02, 0.05)(f), index=np.arange(len(f)) + 100)

    out = decide_mod.decide(as_series, x, model_cfg())
    assert out["base"].tolist() == [10, 10, 0, 0] and out["acid"].tolist() == [0, 0, 5, 0]


def test_three_actions():
    spec = {"pv": "ph", "actions": {"base": {"direction": 1}, "lime": {"direction": 1},
                                    "acid": {"direction": -1}}}
    cfg = model_cfg() | {"actions": {"base": {"direction": 1, "sums": []},
                                     "lime": {"direction": 1, "sums": []},
                                     "acid": {"direction": -1, "sums": []}},
                         "caps": {"base": 2.0, "lime": 3.0, "acid": 5.0},
                         "features": FEATURES + ["lime"]}

    def effect(f):  # lime is stronger per unit than base
        return 0.1 * f["base"].to_numpy() + 0.3 * f["lime"].to_numpy() - 0.1 * f["acid"].to_numpy()

    out = decide_mod.decide(effect, rows([6.1, 7.8]).assign(lime=0.0), cfg)
    assert out.loc[0, ["base", "lime", "acid"]].tolist() == [0, 3, 0]  # 7.0 with lime x3
    assert out.loc[1, ["base", "lime", "acid"]].tolist() == [0, 0, 5]  # capped at 7.3
    times = pd.date_range("2026-01-01", periods=3, freq="1min")
    f = pd.DataFrame({"time": times, "base": [0.0, 1.0, 0.0], "lime": [0.0, 1.0, 0.0],
                      "acid": 0.0})
    dec = pd.DataFrame({"base": [1.0, 0.0, 0.0], "lime": [1.0, 0.0, 0.0], "acid": 0.0,
                        "fallback": False, "reason": ""})
    r = decide_mod.replay(f, dec, list(spec["actions"]))["all"]
    assert r["compared_steps"] == 2 and r["action_agreement"] == 1.0  # "several" == "several"


def test_replay_needs_one_unit_and_accepts_string_times():
    f = pd.DataFrame({"time": ["2026-01-01 00:00", "2026-01-01 00:01"], "base": [1.0, 2.0],
                      "acid": 0.0})
    dec = pd.DataFrame({"base": [2.0, 0.0], "acid": 0.0, "fallback": False, "reason": ""})
    assert decide_mod.replay(f, dec, ["base", "acid"])["all"]["compared_steps"] == 1
    with pytest.raises(ValueError):
        decide_mod.replay(pd.concat([f, f]), pd.concat([dec, dec]), ["base", "acid"])


def habit_train():
    ph = np.repeat([4.1, 4.4, 5.1, 9.1, 3.0], [150, 150, 150, 150, 20])
    t = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=len(ph), freq="1min"),
                      "ph": ph, "mode": "plc", "flow": 2.0})
    t["base"] = np.where(ph < 6, 2.0, 0.0) * np.tile([0, 1], len(ph) // 2)
    t["acid"] = np.where(ph > 8, 4.0, 0.0)
    return t


def test_habit_table_lookup_gap_and_sparse_bins():
    train = habit_train()
    cfg = decide_mod.make_config(train, SPEC | {"guard": []}, FEATURES, "habit")
    assert cfg["table"]["centers"] == [4.125, 4.375, 5.125, 9.125]  # 3.0 has only 20 rows
    out = decide_mod.decide(lambda x: np.zeros(len(x)), rows([4.2, 9.1, 4.7, 3.0]), cfg)
    assert out["base"].tolist()[:2] == [1.0, 0.0] and out.loc[1, "acid"] == 4.0
    assert out["fallback"].tolist() == [False, False, True, True]  # 4.7 sits in a missing bin
    assert out.loc[2, "reason"] == "predicted_value_not_in_table" and out.loc[2, "base"] == 0


def test_habit_table_refuses_acid_below_base_unless_the_period_is_excluded():
    train = habit_train()
    train.loc[:149, "acid"] = 60.0  # an odd period: acid at pH 4.1
    with pytest.raises(ValueError):
        decide_mod.make_config(train, SPEC, FEATURES, "habit")
    spec = SPEC | {"exclude": [[str(train["time"][0]), str(train["time"][150])]]}
    cfg = decide_mod.make_config(train, spec, FEATURES, "habit")
    assert 4.125 not in cfg["table"]["centers"]


def test_config_requires_guarded_features_and_a_target_in_band():
    train = habit_train()
    with pytest.raises(ValueError):
        decide_mod.make_config(train, SPEC, ["ph", "base"], "model", 7, [6.5, 7.5])
    with pytest.raises(ValueError):
        decide_mod.make_config(train, SPEC, FEATURES, "model", 8, [6.5, 7.5])


def test_config_records_operating_point_and_refuses_a_target_outside_history():
    train = frame()
    train.loc[:49, "mode"], train.loc[:49, "ph"] = "ai", 10.0  # another controller, elsewhere
    spec = SPEC | {"controller": {"column": "mode", "value": "plc"}}
    cfg = decide_mod.make_config(train, spec, FEATURES, "model", 7.0, [6.5, 7.5])
    plc = train[train["mode"] == "plc"]
    op = cfg["operating_point"]
    assert op["pv_p5_p50_p95"][1] == plc["ph"].median()
    assert op["inside_band_share"] == plc["ph"].between(6.5, 7.5).mean()
    assert op["action_at_median"]["base"] == plc.loc[plc["base"] > 0, "ph"].median()
    assert "inside_band_share" not in decide_mod.operating_point(plc, spec)
    with pytest.raises(ValueError, match="outside the range"):  # no step ever came near 9.15
        decide_mod.make_config(plc, spec, FEATURES, "model", 9.15, [9.1, 9.2])
    # the range check uses every training row (what the model saw), whichever controller ran
    assert decide_mod.make_config(train, spec, FEATURES, "model", 9.15, [9.1, 9.2])["target"] == 9.15
    with pytest.raises(ValueError, match="outside the range"):
        decide_mod.make_config(train, spec, FEATURES, "model", 11.0, [10.5, 11.5])
    json.dumps(cfg, allow_nan=False)


def test_operating_point_without_controller_rows_or_valid_values():
    train = frame()
    none = decide_mod.operating_point(train, SPEC | {"controller": {"column": "mode", "value": "x"}})
    assert none == {"pv_p5_p50_p95": None, "action_at_median": {}}
    train.loc[train["acid"] > 0, "ph"] = np.nan  # acid only ever ran with an invalid pv
    op = decide_mod.operating_point(train, SPEC, band=[6.5, 7.5])
    assert "acid" not in op["action_at_median"] and "base" in op["action_at_median"]
    json.dumps(op, allow_nan=False)


def test_replay_compares_with_the_next_step_and_splits_groups():
    times = pd.date_range("2026-01-01", periods=6, freq="1min").delete(4)
    f = pd.DataFrame({"time": times, "base": [0.0, 3.0, 0.0, 2.0, 1.0], "acid": 0.0,
                      "mode": ["plc", "plc", "ai", "ai", "ai"]})
    dec = pd.DataFrame({"base": [3.0, 0.0, 2.0, 9.0, 0.0], "acid": 0.0, "fallback": False,
                        "reason": ""})
    r = decide_mod.replay(f, dec, ["base", "acid"], by="mode")
    assert r["all"]["compared_steps"] == 3 and r["all"]["action_agreement"] == 1.0
    assert r["all"]["base_mean_recommended"] == r["all"]["base_mean_actual"] == 5 / 3
    assert r["plc"]["compared_steps"] == 2 and r["ai"]["compared_steps"] == 1


# control_package ---------------------------------------------------------------------------

def test_consistency_counts_identical_rows():
    package = load("control_package")
    f = frame(n=50)
    same = package.consistency(lambda t: f.set_index("time").loc[t], f, FEATURES, samples=20)
    assert same["identical"] == 20
    off = package.consistency(lambda t: f.set_index("time").loc[t, FEATURES] + 1, f, FEATURES,
                              samples=5)
    assert off["identical"] == 0 and len(off["mismatched_first"]) == 5


def test_packaged_model_reloads_in_a_clean_interpreter(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    joblib = pytest.importorskip("joblib")
    from sklearn.linear_model import LinearRegression
    package = load("control_package")
    f = frame()
    model = LinearRegression().fit(f[FEATURES], f["target"] - f["ph"])
    joblib.dump(model, tmp_path / "m.joblib")
    cfg = decide_mod.make_config(f, SPEC, FEATURES, "model", 7.0, [6.5, 7.5])
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    try:  # artifacts under tmp_path; the sqlite default would write ./mlruns into the repo
        experiment = mlflow.create_experiment("control", (tmp_path / "artifacts").as_uri())
        with mlflow.start_run(experiment_id=experiment):
            uri, passed = package.log_control_model(tmp_path / "m.joblib",
                                                    tmp_path / "config.json", f.head(20))
    finally:
        mlflow.set_tracking_uri(None)
    assert passed and uri
