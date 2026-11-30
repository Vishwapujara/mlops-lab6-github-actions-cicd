"""Classification and calibration metrics, and the reliability plot."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score


def expected_calibration_error(y_true, proba, n_bins=10):
    """Average gap between predicted probability and observed spam rate, weighted by bin size."""
    bins = np.minimum((proba * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(y_true[mask].mean() - proba[mask].mean())
    return float(ece)


def metrics(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "ece": expected_calibration_error(y_true, proba),
    }


def reliability_figure(y_true, probas, path):
    """Predicted probability vs observed spam rate; the diagonal is perfect calibration."""
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfectly calibrated")
    for name, proba in probas.items():
        observed, predicted = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, marker="o",
                label=f"{name} (Brier {brier_score_loss(y_true, proba):.4f}, "
                      f"ECE {expected_calibration_error(y_true, proba):.4f})")
    ax.set(title="Reliability on the held-out test set", xlabel="predicted spam probability",
           ylabel="observed spam rate")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
