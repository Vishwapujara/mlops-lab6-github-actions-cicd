"""Train, calibrate and evaluate the spam classifier.

  python -m spam.train --params params.yaml --out artifacts
  python -m spam.train --n-estimators 50 --calibration none     # override params.yaml

Writes to --out: model.joblib, metrics.json, reliability.png, model_card.md
"""

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator

from spam import data
from spam.evaluate import metrics, reliability_figure


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--n-estimators", type=int, help="override model.n_estimators")
    parser.add_argument("--calibration", choices=["isotonic", "sigmoid", "none"], help="override model.calibration")
    return parser.parse_args(argv)


def load_params(args):
    params = yaml.safe_load(Path(args.params).read_text())
    if args.n_estimators:
        params["model"]["n_estimators"] = args.n_estimators
    if args.calibration:
        params["model"]["calibration"] = args.calibration
    return params


def train(params):
    """Fit the forest on the train split, then calibrate its probabilities on the separate calibration split."""
    d, m = params["data"], params["model"]
    df = data.load(d["path"])
    train_df, calib_df, test_df = data.split(df, d["test_size"], d["calibration_size"], d["seed"])
    x_train, y_train = data.xy(train_df)
    x_calib, y_calib = data.xy(calib_df)
    x_test, y_test = data.xy(test_df)

    forest = RandomForestClassifier(n_estimators=m["n_estimators"], max_depth=m["max_depth"],
                                    min_samples_leaf=m["min_samples_leaf"], n_jobs=-1, random_state=d["seed"])
    forest.fit(x_train, y_train)
    if m["calibration"] == "none":
        model = forest
    else:
        # FrozenEstimator: calibrate the already-trained forest without refitting it.
        model = CalibratedClassifierCV(FrozenEstimator(forest), method=m["calibration"]).fit(x_calib, y_calib)

    raw_proba = forest.predict_proba(x_test)[:, 1]
    proba = model.predict_proba(x_test)[:, 1]
    sizes = {"rows_after_dedup": len(df), "train": len(train_df), "calibration": len(calib_df), "test": len(test_df)}
    return model, metrics(y_test, proba), metrics(y_test, raw_proba), (y_test, raw_proba, proba), sizes


def model_card(params, result, out):
    m, d, n = params["model"], params["data"], result["sizes"]
    split = f"{n['train']} train / {n['calibration']} calibration / {n['test']} test"
    forest = f"{m['n_estimators']} trees, max_depth={m['max_depth']}, min_samples_leaf={m['min_samples_leaf']}"
    rows = "\n".join(f"| {k} | {v:.4f} | {result['uncalibrated'][k]:.4f} |" for k, v in result["test"].items())
    return f"""# Spam classifier – model card

| | |
|---|---|
| Trained | {result['trained_at']} |
| Git commit | `{result['git_sha']}` |
| Workflow run | {result['run_url']} |
| Data | `{d['path']}` (sha256 `{result['data_sha256']}`), {n['rows_after_dedup']} unique rows |
| Split | {split} (stratified, seed {d['seed']}) |
| Model | RandomForest, {forest} |
| Calibration | {m['calibration']} |

## Held-out test metrics

| metric | calibrated model | before calibration |
|---|---|---|
{rows}

![Reliability](reliability.png)

Intended use: course lab demo of CI/CD for ML. Not for filtering real email.
"""


def main(argv=None):
    args = parse_args(argv)
    params = load_params(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    model, test_metrics, raw_metrics, (y_test, raw_proba, proba), sizes = train(params)
    joblib.dump(model, out / "model.joblib")
    probas = {"before calibration": raw_proba}
    if params["model"]["calibration"] != "none":
        probas[f"after {params['model']['calibration']} calibration"] = proba
    reliability_figure(y_test, probas, out / "reliability.png")

    result = {
        "test": test_metrics, "uncalibrated": raw_metrics, "params": params["model"], "sizes": sizes,
        "data_sha256": data.file_hash(params["data"]["path"]),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": os.environ.get("GITHUB_SHA", "local")[:7],
        "run_url": os.environ.get("RUN_URL", "local run"),
        "train_seconds": round(time.time() - started, 1),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    (out / "model_card.md").write_text(model_card(params, result, out))
    print(json.dumps({"test": test_metrics, "before_calibration": raw_metrics, "sizes": sizes}, indent=2))
    return result


if __name__ == "__main__":
    main()
