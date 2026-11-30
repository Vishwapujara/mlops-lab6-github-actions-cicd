"""Quality gate: decide whether a candidate model may replace the production model.

  python -m spam.gate --candidate artifacts/metrics.json --champion champion/metrics.json --report report.md

Checks the candidate against the absolute bars in params.yaml and, if a production model
exists, against its metrics. Writes a Markdown report (used for the job summary and the PR
comment), sets `promote=true|false` in $GITHUB_OUTPUT, and exits 1 if any check fails.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

MARKER = "<!-- model-report -->"


def checks(candidate, champion, gate):
    """Return a list of (name, passed, detail)."""
    c = candidate["test"]
    out = [
        ("ROC AUC", c["roc_auc"] >= gate["min_roc_auc"], f"{c['roc_auc']:.4f} ≥ {gate['min_roc_auc']}"),
        ("F1", c["f1"] >= gate["min_f1"], f"{c['f1']:.4f} ≥ {gate['min_f1']}"),
        ("Brier score", c["brier"] <= gate["max_brier"], f"{c['brier']:.4f} ≤ {gate['max_brier']}"),
        ("Calibration error (ECE)", c["ece"] <= gate["max_ece"], f"{c['ece']:.4f} ≤ {gate['max_ece']}"),
    ]
    if champion:
        p = champion["test"]
        drop = p["roc_auc"] - c["roc_auc"]
        increase = c["brier"] - p["brier"]
        out += [
            ("ROC AUC vs production", drop <= gate["max_roc_auc_drop"],
             f"change {-drop:+.4f} (may drop ≤ {gate['max_roc_auc_drop']})"),
            ("Brier vs production", increase <= gate["max_brier_increase"],
             f"change {increase:+.4f} (may rise ≤ {gate['max_brier_increase']})"),
        ]
    return out


def report(candidate, champion, results, promote):
    c = candidate["test"]
    p = champion["test"] if champion else None
    lines = [MARKER, f"## {'✅ Model passes the quality gate' if promote else '❌ Model fails the quality gate'}", ""]
    m = candidate["params"]
    lines.append(f"Candidate: RandomForest, {m['n_estimators']} trees, calibration **{m['calibration']}** · "
                 f"commit `{candidate['git_sha']}` · data `{candidate['data_sha256']}`")
    lines.append("")
    if p:
        lines.append(f"Production model: commit `{champion['git_sha']}`, trained {champion['trained_at']}")
    else:
        lines.append("No production model yet - only the absolute bars apply.")
    lines += ["", "| metric | candidate | production | change |", "|---|---|---|---|"]
    for k in ["roc_auc", "f1", "accuracy", "precision", "recall", "brier", "ece"]:
        prod = f"{p[k]:.4f}" if p else "–"
        change = f"{c[k] - p[k]:+.4f}" if p else "–"
        lines.append(f"| {k} | {c[k]:.4f} | {prod} | {change} |")
    lines += ["", "| check | result | detail |", "|---|---|---|"]
    lines += [f"| {name} | {'✅ pass' if ok else '❌ fail'} | {detail} |" for name, ok, detail in results]
    u = candidate["uncalibrated"]
    lines += ["", f"Calibration effect on this candidate: Brier {u['brier']:.4f} → {c['brier']:.4f}, "
                  f"ECE {u['ece']:.4f} → {c['ece']:.4f}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--champion", help="metrics.json of the production model (may not exist yet)")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--report", default="report.md")
    args = parser.parse_args(argv)

    candidate = json.loads(Path(args.candidate).read_text())
    champion_path = Path(args.champion) if args.champion else None
    champion = json.loads(champion_path.read_text()) if champion_path and champion_path.exists() else None
    gate = yaml.safe_load(Path(args.params).read_text())["gate"]

    results = checks(candidate, champion, gate)
    promote = all(ok for _, ok, _ in results)
    text = report(candidate, champion, results, promote)
    Path(args.report).write_text(text)
    print(text)
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"promote={'true' if promote else 'false'}\n")
    return 0 if promote else 1


if __name__ == "__main__":
    sys.exit(main())
