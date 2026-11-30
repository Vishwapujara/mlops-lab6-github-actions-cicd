# MLOps Lab 6 – GitHub Actions: CI/CD and Continuous Training for an ML Model

Lab submission for DADS7305 MLOps (Northeastern University), GitHub Actions (CI/CD) topic.
Based on the course lab [Github_Labs/Lab2](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Github_Labs/Lab2)
("model retraining on push" + "periodic model calibration" workflows).

The original lab has two workflows that retrain a random forest on synthetic data and **commit every
model file back into git**, with no tests and no checks on whether the new model is any good. This
version rebuilds the **GitHub Actions side** into a full ML CI/CD setup: a CI workflow (lint + test
matrix), a **reusable model pipeline** (train → calibrate → evaluate → **quality gate against the
production model**), a **PR bot** that trains the PR's version and comments the comparison, and a
**gated release** that publishes passing models as **GitHub Releases** instead of committing binaries.

The data is [UCI Spambase](https://archive.ics.uci.edu/dataset/94/spambase): 4,601 emails (39% spam)
described by 57 word / character frequency features, saved in `data/spambase.csv`.

**See it running:** [Actions tab](https://github.com/Vishwapujara/mlops-lab6-github-actions-cicd/actions) ·
[Releases (production models)](https://github.com/Vishwapujara/mlops-lab6-github-actions-cicd/releases) ·
[PR #1 with the bot's model report](https://github.com/Vishwapujara/mlops-lab6-github-actions-cicd/pull/1)

## Source

`original/` contains the unmodified course lab (`workflows/`, `src/`, `README.md`, `requirements.txt`).

## Problems in the original lab

| Problem | Where |
|---|---|
| **No quality gate** – every retrained model is committed, however bad | `model_calibration_on_push.yml` |
| **Meaningless evaluation** – `evaluate_model.py` regenerates the *same* synthetic data (`random_state=0`) it trained on, so F1 is measured on training data; `n_samples=random.randint(0, 2000)` can be **0**, which crashes | `train_model.py`, `evaluate_model.py` |
| **Model binaries committed to git** on every run – the repo grows forever | "Commit and Push Changes" step |
| **The nightly workflow can't work** – wrong paths, `$metrics_filename` is never defined in the step that uses it, `metrics/` and `models/` are never created | `model_calibration.yml` |
| **No `permissions:`** – `git push` with `GITHUB_TOKEN` fails under GitHub's default read-only token | both workflows |
| **"Calibration" never happens** – the calibration workflow only retrains | both workflows |
| Deprecated `actions/*@v2` (`upload-artifact@v2` is shut down), Python 3.9 (end of life), no tests, no caching, setup copy-pasted per workflow | both workflows |

## My changes

### GitHub Actions changes (the core of the lab)

| | Original lab | This submission |
|---|---|---|
| **Workflows** | 2 near-duplicate retrain workflows | 4 workflows with separate jobs: **`ci.yml`** (code), **`model-pipeline.yml`** (reusable ML pipeline), **`train-and-release.yml`** (continuous training + delivery), **`pr-model-report.yml`** (PR feedback) |
| **Reuse** | Every step copy-pasted | A **reusable workflow** (`workflow_call` with inputs and outputs) runs the identical pipeline for `main` and for PRs; a **composite action** (`.github/actions/setup-env`) does Python + pip cache + install in every job |
| **Code CI** | None | Ruff lint (findings appear as **inline annotations** on the PR) → pytest on a **matrix of Python 3.11 / 3.12 / 3.13** (`fail-fast: false`), JUnit reports uploaded as artifacts |
| **Triggers** | push, a broken cron | push to `main` **with path filters** (only model-related changes retrain), **weekly `schedule`**, **`workflow_dispatch` with inputs** (trees, calibration method), `pull_request` |
| **Quality gate** | None | `spam.gate` checks absolute bars (ROC AUC ≥ 0.95, F1 ≥ 0.90, Brier ≤ 0.06, ECE ≤ 0.04) **and** compares with the **production model** (ROC AUC may drop ≤ 0.003, Brier may rise ≤ 0.003). A failure fails the job, so the check turns red |
| **Where models live** | Committed into git | **GitHub Releases**: each passing model is a release (`model-vN`) with `model.joblib`, `metrics.json`, `model_card.md` and the reliability plot. The **latest release is production**; the next run downloads its `metrics.json` with `gh release download` to compare against |
| **Job outputs → conditions** | – | The gate writes `promote=true/false` to `$GITHUB_OUTPUT`; the reusable workflow exposes it as an output; the `release` job runs only `if: promote == 'true' && ref == main` |
| **Reporting** | – | Gate report written to the **job summary** (`$GITHUB_STEP_SUMMARY`) on every run, used as the release notes, and posted on PRs by a bot (`actions/github-script`) as **one comment that is updated in place** on every push (found by a hidden marker) |
| **Permissions** | None declared | `contents: read` by default; only the `release` job gets `contents: write`, only the `comment` job gets `pull-requests: write` |
| **Deployment tracking** | – | The release job uses a **`production` environment**, so every release shows under *Deployments* with a link |
| **Concurrency** | – | CI and PR runs **cancel outdated runs** on new pushes; releases **queue** instead (never cancel a half-published release) |
| **Robustness** | – | `timeout-minutes` on every job, `if: always()` for summaries/reports, current action versions (`checkout@v7`, `setup-python@v7`, `upload-artifact@v7`, `download-artifact@v8`, `github-script@v9`); all workflows validated with **actionlint** |

### Model and data changes

| | Original lab | This submission |
|---|---|---|
| **Data** | `make_classification` synthetic data, random size | UCI Spambase; **391 exact duplicate rows removed** so no email is in both train and test |
| **Split** | Train and "test" on the same generated data | Stratified **train (2,526) / calibration (842) / held-out test (842)**, fixed seed |
| **Calibration** | Named, never done | Real **probability calibration** (isotonic or sigmoid via `CalibratedClassifierCV(FrozenEstimator(forest))`) on the separate calibration split, measured with **Brier score** and **expected calibration error (ECE)**, plus a reliability plot |
| **Metrics** | F1 only | Accuracy, precision, recall, F1, ROC AUC, Brier, ECE – before and after calibration |
| **Config** | Hard-coded | `params.yaml` (data split, model, calibration, gate thresholds) |
| **Traceability** | Timestamp in a filename | Model card with git commit, workflow run link, data file SHA-256, split sizes and parameters |
| **Tests** | None | 10 pytest tests (data dedup/split, ECE and metrics, training artifacts, calibration helps, gate logic incl. regression vs production, CLI exit code and `GITHUB_OUTPUT`) |

## How the workflows fit together

```
push to main (src/, data/, params.yaml)  ┐
weekly schedule (Mon 06:00 UTC)          ├─► train-and-release.yml ─► model-pipeline.yml ─► release job
"Run workflow" button (inputs)           ┘                              train → gate          (if promote)
                                                                          │                  GitHub Release model-vN
pull request (src/, data/, params.yaml) ───► pr-model-report.yml ─► model-pipeline.yml ─► comment job
                                                                                          (bot comment on the PR)
push / pull request (any code) ────────────► ci.yml: lint ─► test (3.11, 3.12, 3.13)
```

## Results from the real runs

| What happened | Outcome |
|---|---|
| First push to `main` ([run](https://github.com/Vishwapujara/mlops-lab6-github-actions-cicd/actions/runs/46444502913)) | No production model yet → absolute bars only → passed → **released [`model-v1`](https://github.com/Vishwapujara/mlops-lab6-github-actions-cicd/releases/tag/model-v1)** (isotonic calibration: ROC AUC 0.9873, F1 0.9208, Brier 0.0411, ECE 0.0172) |
| [PR #1](https://github.com/Vishwapujara/mlops-lab6-github-actions-cicd/pull/1) sets `calibration: none` | Bot comment: **❌ fails the quality gate** – ECE 0.0553 > 0.04 and Brier +0.0045 vs production. Code checks (lint, tests on 3 Pythons) ✅, model check ❌ → the PR can't be merged unnoticed. Nothing is released from a PR |
| Fixing a test and pushing again to the PR | The **same bot comment was updated** (still one comment) |
| Test-only change pushed to `main` | CI ran; training did **not** (path filter) |
| Manual run: 400 trees, `sigmoid` ([run](https://github.com/Vishwapujara/mlops-lab6-github-actions-cicd/actions/runs/46445617943)) | Compared with `model-v1`: ROC AUC +0.0005, Brier +0.0001 (within tolerance) → **released [`model-v2`](https://github.com/Vishwapujara/mlops-lab6-github-actions-cicd/releases/tag/model-v2)**, now production |

Calibration matters on this data: the raw forest's probabilities are off by 5.5 points on average
(ECE 0.0553); isotonic calibration brings that to 1.7 (0.0172) with the same ROC AUC.

## 1. What you need

**To see it work: nothing.** Everything runs on GitHub's servers – open the
[Actions tab](https://github.com/Vishwapujara/mlops-lab6-github-actions-cicd/actions),
[Releases](https://github.com/Vishwapujara/mlops-lab6-github-actions-cicd/releases) and
[PR #1](https://github.com/Vishwapujara/mlops-lab6-github-actions-cicd/pull/1).

**To run the workflows yourself:** a free GitHub account (to fork the repo).

**To run the code locally (optional):**

| Tool | Version | Notes |
|---|---|---|
| Python | **3.11, 3.12 or 3.13** (tested on 3.13.15) | [python.org/downloads](https://www.python.org/downloads/); on Windows tick "Add python.exe to PATH" |
| Git | any | to clone |

Packages are pinned in `requirements.txt` (scikit-learn 1.9.1, pandas 3.1.0, matplotlib 3.11.2, PyYAML 6.0.3,
joblib 1.6.0) and `requirements-dev.txt` (+ pytest 9.2.0, ruff 0.17.6). No internet needed after installing –
the data is in the repo.

## 2. Run the workflows on your own fork

1. Click **Fork** at the top of this repo.
2. In your fork, open the **Actions** tab and click **"I understand my workflows, go ahead and enable them"**
   (GitHub disables workflows on new forks).
3. **First release:** Actions → **Train and release model** → **Run workflow** → *Run*. After ~1.5 minutes the
   run is green, its summary shows the gate report, and **Releases** has `model-v1` with `model.joblib`,
   `metrics.json`, `model_card.md` and `reliability.png`.
4. **PR check:** edit `params.yaml` in your fork (pencil icon), change `calibration: isotonic` to
   `calibration: none`, choose **"Create a new branch … and start a pull request"**, and open the PR.
   Within ~2 minutes: *CI* passes, *Model report on pull request / pipeline / gate* fails, and a bot comment
   shows the comparison table with ❌ on ECE and Brier.
5. **Manual run with inputs:** Actions → **Train and release model** → **Run workflow**, set
   *Calibration method* = `sigmoid`, *Number of trees* = `400` → a passing run publishes `model-v2`.

The weekly schedule also retrains every Monday at 06:00 UTC (on forks, scheduled runs start once Actions is enabled).

## 3. Run the same steps locally (optional)

```bash
git clone https://github.com/Vishwapujara/mlops-lab6-github-actions-cicd.git
cd mlops-lab6-github-actions-cicd
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

ruff check src tests                   # -> All checks passed!
pytest -v                              # -> 10 passed

export PYTHONPATH=src                  # Windows (PowerShell): $env:PYTHONPATH="src"
python -m spam.train --out artifacts   # trains, calibrates, writes artifacts/
python -m spam.gate --candidate artifacts/metrics.json --report report.md
```

`spam.train` prints the held-out metrics before and after calibration:

```
"test":               {"accuracy": 0.9359, "f1": 0.9208, "roc_auc": 0.9874, "brier": 0.0416, "ece": 0.0173, ...}
"before_calibration": {"accuracy": 0.9442, "f1": 0.9285, "roc_auc": 0.9877, "brier": 0.0456, "ece": 0.0553, ...}
```

and `spam.gate` prints the same report the bot posts, ending with ✅/❌ per check (exit code 0 = pass, 1 = fail).
Add `--champion path/to/production/metrics.json` to compare against a production model, e.g. one downloaded with
`gh release download --pattern metrics.json --dir champion`. Try `--calibration none` on `spam.train` to see the gate fail.

## Project layout

| Path | What it is |
|---|---|
| `.github/workflows/ci.yml` | Lint + test matrix on every push and PR |
| `.github/workflows/model-pipeline.yml` | Reusable workflow: train → gate (+ job summary, artifacts) |
| `.github/workflows/train-and-release.yml` | Push / schedule / manual → pipeline → gated GitHub Release |
| `.github/workflows/pr-model-report.yml` | PR → pipeline → bot comment |
| `.github/actions/setup-env/action.yml` | Composite action: Python + pip cache + install + PYTHONPATH |
| `params.yaml` | Data split, model, calibration and gate thresholds |
| `src/spam/data.py` | Load, dedupe, split |
| `src/spam/train.py` | Train, calibrate, evaluate, write artifacts and model card |
| `src/spam/evaluate.py` | Metrics, ECE, reliability plot |
| `src/spam/gate.py` | Quality gate + Markdown report + `GITHUB_OUTPUT` |
| `tests/` | pytest suite |
| `data/spambase.csv` | UCI Spambase with readable column names |
| `original/` | Unmodified course lab |
