"""Train Random Forest on the 5 features and persist the model + held-out test set.

Usage:
    python 3_train_model.py \
        --normal data/features_normal.csv \
        --jamming data/features_jamming.csv \
        --out models/rf_model.pkl
"""
from __future__ import annotations

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split

from common import FEATURE_NAMES


def main() -> int:
    p = argparse.ArgumentParser(description="Train RF jamming classifier")
    p.add_argument("--normal", default="data/features_normal.csv")
    p.add_argument("--jamming", default="data/features_jamming.csv")
    p.add_argument("--out", default="models/rf_model.pkl")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--n-estimators", type=int, default=100)
    p.add_argument("--cv", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df_normal = pd.read_csv(args.normal)
    df_jamming = pd.read_csv(args.jamming)
    df_normal["label"] = 0
    df_jamming["label"] = 1

    df = pd.concat([df_normal, df_jamming], ignore_index=True)
    df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    print(f"Dataset: {len(df_normal)} normal + {len(df_jamming)} jamming = {len(df)}")

    X = df[FEATURE_NAMES]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        class_weight="balanced",
        random_state=args.seed,
        n_jobs=-1,
    )

    cv_scores = cross_val_score(model, X_train, y_train, cv=args.cv, n_jobs=-1)
    print(f"CV accuracy: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

    model.fit(X_train, y_train)
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"Train acc: {train_acc:.3f}    Test acc: {test_acc:.3f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_names": FEATURE_NAMES,
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
        },
        args.out,
    )

    test_path = os.path.join(os.path.dirname(args.out), "test_split.npz")
    np.savez(test_path, X_test=X_test.values, y_test=y_test.values,
             feature_names=np.array(FEATURE_NAMES))
    print(f"Model -> {args.out}")
    print(f"Test split -> {test_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
