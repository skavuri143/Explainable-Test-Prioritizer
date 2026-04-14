
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import shap
from .features import FEATURE_COLUMNS, ID_COLUMN
from .modeling import load_model, load_csv, validate_input_frame

def build_explanations(input_csv, model_dir="models", output_dir="outputs", top_k=10):
    df = load_csv(input_csv)
    validate_input_frame(df)
    model = load_model(model_dir)
    sample = df.head(top_k).copy()
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample[FEATURE_COLUMNS])
    arr = np.asarray(shap_values)
    # normalize shape to (n_samples, n_features)
    if arr.ndim == 3:
        # common output: (n_samples, n_features, n_classes) or (n_classes, n_samples, n_features)
        if arr.shape[2] == 2:
            values = arr[:, :, 1]
        elif arr.shape[0] == 2:
            values = arr[1]
        else:
            values = arr.reshape(arr.shape[0], -1)[:, :len(FEATURE_COLUMNS)]
    elif arr.ndim == 2:
        values = arr
    else:
        values = np.atleast_2d(arr)
    records = []
    for row_idx, (_, row) in enumerate(sample.iterrows()):
        vals = np.asarray(values[row_idx]).ravel()
        paired = [(feature, float(vals[i])) for i, feature in enumerate(FEATURE_COLUMNS)]
        paired.sort(key=lambda x: abs(float(x[1])), reverse=True)
        records.append({
            "test_id": row[ID_COLUMN],
            "top_feature_drivers": [
                {"feature": feature, "shap_value": round(value, 6)}
                for feature, value in paired[:3]
            ],
        })
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "explanations.json"
    output_path.write_text(json.dumps({"explanations": records}, indent=2))
    return {"output_json": str(output_path), "count": len(records)}
