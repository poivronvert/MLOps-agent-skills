#!/usr/bin/env python3
"""Package a control decision as an MLflow pyfunc model, prove it loads in a clean
interpreter, and prove the live feature code reproduces the training features.

- ControlModel: input = model feature rows, output = control_decide.decide() columns.
- log_control_model(): logs the fitted model (joblib) + decision config + this folder's code
  (and your feature code via `code_paths`), then reloads it in an isolated subprocess and
  compares with the in-process decisions. Same environment: it catches missing code paths and
  artifacts, not package differences; check the logged requirements.txt.
- consistency(): recompute sampled training rows with your live feature function and count
  the identical ones. Anything below 100% is training/serving skew to fix before delivery.

CLI:
    python control_package.py --model model.joblib --config config.json --example rows.parquet \
        [--code-path features.py ...] [--name control]
needs MLFLOW_TRACKING_URI and an active experiment (MLFLOW_EXPERIMENT_NAME). Logging uploads
the example rows to the tracking server: use rows you are allowed to store there.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# Process data is often confidential: no MLflow usage telemetry unless the user opts in.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
HERE = Path(__file__).resolve().parent
LOAD_SCRIPT = """import sys, mlflow.pyfunc, pandas as pd
x = pd.read_parquet(sys.argv[2])
mlflow.pyfunc.load_model(sys.argv[1]).predict(x).to_parquet(sys.argv[3])
"""


def _model_class():
    """ControlModel, imported by module name so the pickle refers to `control_package`
    (shipped in code_paths) and not to whatever name the caller loaded this file under."""
    sys.path.insert(0, str(HERE))
    import control_package
    return control_package.ControlModel


try:
    import mlflow.pyfunc

    class ControlModel(mlflow.pyfunc.PythonModel):
        """Input: model feature rows. Output: see control_decide.decide()."""

        def load_context(self, context):
            import joblib
            sys.path.insert(0, str(HERE))
            import control_decide
            self.decide = control_decide.decide
            self.model = joblib.load(context.artifacts["model"])
            self.cfg = json.loads(Path(context.artifacts["config"]).read_text("utf-8"))

        def predict(self, context, model_input, params=None):
            features = self.cfg["features"]
            return self.decide(lambda f: self.model.predict(f[features]), model_input, self.cfg)
except ImportError:  # mlflow is only needed to package; --help and consistency() work without
    ControlModel = None


def load_check(uri, x, expected, tracking_uri=None):
    """Reload in a fresh isolated interpreter (no script folder on the path, empty working
    folder), so missing code paths or artifacts fail here and not at the site."""
    env = dict(os.environ)
    if tracking_uri:
        env["MLFLOW_TRACKING_URI"] = tracking_uri
    with tempfile.TemporaryDirectory() as tmp:
        x.to_parquet(Path(tmp) / "in.parquet")
        subprocess.run([sys.executable, "-I", "-c", LOAD_SCRIPT, uri, "in.parquet",
                        "out.parquet"], cwd=tmp, env=env, check=True)
        got = pd.read_parquet(Path(tmp) / "out.parquet")
    return bool(got.reset_index(drop=True).equals(expected.reset_index(drop=True)))


def log_control_model(model_path, config_path, example, code_paths=(), name="control",
                      pip_requirements=None):
    """Log inside an active MLflow run; returns (model_uri, load_check_passed)."""
    import joblib
    import mlflow
    sys.path.insert(0, str(HERE))
    import control_decide
    cfg = json.loads(Path(config_path).read_text("utf-8"))
    model = joblib.load(model_path)  # only load model files you trust: joblib runs pickle
    expected = control_decide.decide(lambda f: model.predict(f[cfg["features"]]),
                                     example, cfg)
    info = mlflow.pyfunc.log_model(
        name=name, python_model=_model_class()(),
        artifacts={"model": str(model_path), "config": str(config_path)},
        code_paths=[str(HERE / "control_decide.py"), str(HERE / "control_package.py"),
                    *map(str, code_paths)],
        input_example=example[cfg["features"]], pip_requirements=pip_requirements)
    passed = load_check(info.model_uri, example[cfg["features"]], expected,
                        mlflow.get_tracking_uri())
    mlflow.set_tag("load_check", str(passed))
    return info.model_uri, passed


def consistency(rebuild, dataset, features, samples=200, seed=0, time="time"):
    """rebuild(timestamp) -> one row (Series or 1-row frame) of live features for that step."""
    picked = dataset.sample(min(samples, len(dataset)), random_state=seed)
    mismatched = []
    for _, row in picked.iterrows():
        live = rebuild(row[time])
        live = live.iloc[0] if isinstance(live, pd.DataFrame) else live
        if not np.allclose(live[features].to_numpy(float), row[features].to_numpy(float),
                           rtol=0, atol=1e-9, equal_nan=True):
            mismatched.append(str(row[time]))
    return {"sampled": len(picked), "identical": len(picked) - len(mismatched),
            "mismatched_first": mismatched[:10]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--config", required=True, help="from control_decide.py --out-config")
    p.add_argument("--example", required=True, help="feature rows for the signature and check")
    p.add_argument("--code-path", action="append", default=[])
    p.add_argument("--name", default="control")
    args = p.parse_args(argv)
    if ControlModel is None:
        raise SystemExit("mlflow is not installed")
    if not os.environ.get("MLFLOW_TRACKING_URI"):  # never fall back to a stray ./mlruns
        raise SystemExit("set MLFLOW_TRACKING_URI")
    import mlflow
    read = pd.read_csv if args.example.endswith(".csv") else pd.read_parquet
    with mlflow.start_run():
        uri, passed = log_control_model(args.model, args.config, read(args.example),
                                        args.code_path, args.name)
    print(json.dumps({"model_uri": uri, "load_check": passed}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
