"""Evaluate the trained model: DR, FAR, F1, AUC, ROC plot, feature importances.

Usage:
    python 4_evaluate.py --model models/rf_model.pkl --test models/test_split.npz
"""
from __future__ import annotations

import argparse
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from dashboard import update_kpi


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate RF jamming classifier")
    p.add_argument("--model", default="models/rf_model.pkl")
    p.add_argument("--test", default="models/test_split.npz")
    p.add_argument("--roc-out", default="logs/roc_curve.png")
    p.add_argument("--dashboard", default="logs/dashboard.xlsx")
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    bundle = joblib.load(args.model)
    model = bundle["model"]
    feature_names = bundle["feature_names"]

    data = np.load(args.test, allow_pickle=True)
    X_test, y_test = data["X_test"], data["y_test"]

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= args.threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    dr = tp / (tp + fn) if (tp + fn) else 0.0
    far = fp / (fp + tn) if (fp + tn) else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    auc = roc_auc_score(y_test, y_prob)

    print("=" * 50)
    print(f" Threshold: {args.threshold}")
    print(f" DR  = {dr * 100:6.2f}%   (target > 90%)")
    print(f" FAR = {far * 100:6.2f}%   (target < 5%)")
    print(f" F1  = {f1:.3f}")
    print(f" AUC = {auc:.3f}")
    print(f" Confusion: TP={tp}, FP={fp}, TN={tn}, FN={fn}")
    print("=" * 50)
    print(classification_report(y_test, y_pred, target_names=["normal", "jamming"]))

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="grey", linewidth=0.8)
    plt.xlabel("False Alarm Rate")
    plt.ylabel("Detection Rate")
    plt.title("ROC Əyrisi")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    os.makedirs(os.path.dirname(os.path.abspath(args.roc_out)) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.roc_out, dpi=150)
    print(f"ROC saved -> {args.roc_out}")

    print("\nFeature importance:")
    importances = model.feature_importances_
    for f, i in sorted(zip(feature_names, importances), key=lambda x: -x[1]):
        print(f"  {f:20s} {i * 100:5.1f}%")

    update_kpi(args.dashboard, dr=dr, far=far, f1=f1, auc=auc)
    print(f"Dashboard updated -> {args.dashboard}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
