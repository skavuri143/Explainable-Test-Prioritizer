
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from .features import FEATURE_COLUMNS, TARGET_COLUMN

@dataclass
class TrainingArtifacts:
    model_path: Path
    metadata_path: Path
    metrics: dict

def load_csv(path):
    return pd.read_csv(path)

def validate_input_frame(df: pd.DataFrame) -> None:
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

def train_model(input_csv, model_dir="models", random_state=42) -> TrainingArtifacts:
    df = load_csv(input_csv)
    validate_input_frame(df)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Training data must include target column: {TARGET_COLUMN}")
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=180, max_depth=8, min_samples_leaf=4, random_state=random_state, n_jobs=-1
    )
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_valid)[:, 1]
    preds = (probs >= 0.5).astype(int)
    metrics = {
        "auc": float(roc_auc_score(y_valid, probs)),
        "precision": float(precision_score(y_valid, preds)),
        "recall": float(recall_score(y_valid, preds)),
        "f1": float(f1_score(y_valid, preds)),
        "train_rows": int(len(X_train)),
        "valid_rows": int(len(X_valid)),
        "features": FEATURE_COLUMNS,
    }
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.joblib"
    metadata_path = model_dir / "metadata.json"
    joblib.dump(model, model_path)
    metadata_path.write_text(json.dumps(metrics, indent=2))
    return TrainingArtifacts(model_path=model_path, metadata_path=metadata_path, metrics=metrics)

def load_model(model_dir="models"):
    model_path = Path(model_dir) / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Model file not found. Run train.py first.")
    return joblib.load(model_path)

def recommend_bucket(priority_score: float) -> str:
    if priority_score >= 0.75:
        return "High"
    if priority_score >= 0.45:
        return "Medium"
    return "Low"

def prioritize_tests(input_csv, model_dir="models", output_dir="outputs", top_k=None):
    df = load_csv(input_csv)
    validate_input_frame(df)
    model = load_model(model_dir)
    probs = model.predict_proba(df[FEATURE_COLUMNS])[:, 1]
    normalized_cost = (df["execution_cost"] - df["execution_cost"].min()) / (
        (df["execution_cost"].max() - df["execution_cost"].min()) + 1e-9
    )
    priority_score = 0.75 * probs + 0.15 * df["coverage_gap"] - 0.10 * normalized_cost
    priority_score = np.clip(priority_score, 0, 1)
    out = df.copy()
    out["risk_probability"] = probs.round(6)
    out["priority_score"] = priority_score.round(6)
    out = out.sort_values(["priority_score", "risk_probability"], ascending=False).reset_index(drop=True)
    out["priority_rank"] = np.arange(1, len(out) + 1)
    out["recommended_bucket"] = out["priority_score"].apply(recommend_bucket)
    if top_k is not None:
        out = out.head(top_k).copy()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "prioritized_tests.csv"
    out.to_csv(output_csv, index=False)
    summary = {
        "total_tests_ranked": int(len(out)),
        "high_priority_tests": int((out["recommended_bucket"] == "High").sum()),
        "medium_priority_tests": int((out["recommended_bucket"] == "Medium").sum()),
        "low_priority_tests": int((out["recommended_bucket"] == "Low").sum()),
        "top_5_test_ids": out["test_id"].head(5).tolist(),
        "output_csv": str(output_csv),
    }
    return out, summary
