"""Train the RandomForest gesture classifier (FR-16) and save gesture_model.joblib."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

import config
from collect_data import run_synthetic_generation


def train_gesture_model(csv_path: Path, output_model_path: Path):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        print(f"{csv_path} not found - generating a synthetic bootstrap dataset.")
        run_synthetic_generation(csv_path, samples_per_gesture=150)

    df = pd.read_csv(csv_path)
    if df.empty:
        print("Error: dataset is empty.")
        return False

    feature_cols = [c for c in df.columns if c.startswith("f_")]
    if len(feature_cols) != config.FEATURE_COUNT:
        print(f"Error: expected {config.FEATURE_COUNT} feature columns, found {len(feature_cols)}.")
        return False

    X, y = df[feature_cols].values, df["gesture_key"].astype(str).values
    classes, counts = np.unique(y, return_counts=True)
    print(f"{len(df)} samples, {len(classes)} classes")
    for name, n in zip(classes, counts):
        print(f"  {name}: {n}")
    if counts.min() < 2:
        print("Error: every gesture needs at least 2 samples.")
        return False
    missing = set(config.GESTURE_KEYS_ORDER) - set(classes)
    if missing:
        print(f"Warning: no samples for: {', '.join(sorted(missing))} - these will never be predicted by ML.")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)

    pred = clf.predict(X_te)
    print(f"\nTest accuracy: {accuracy_score(y_te, pred) * 100:.2f}%\n")
    print(classification_report(y_te, pred, zero_division=0))

    joblib.dump({"model": clf, "classes": list(clf.classes_),
                 "feature_count": len(feature_cols)}, str(output_model_path))
    print(f"Model saved to {output_model_path}")
    return True


def main():
    p = argparse.ArgumentParser(description="Train RandomForest gesture classifier.")
    p.add_argument("--csv", default=str(config.DATA_DIR / "gestures_data.csv"))
    p.add_argument("--out", default=str(config.MODEL_PATH))
    a = p.parse_args()
    train_gesture_model(Path(a.csv), Path(a.out))


if __name__ == "__main__":
    main()
