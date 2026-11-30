"""BRFSS 2023 multiclass MLP, input contract and saved preprocessing."""
from pathlib import Path
import json
import math
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
SCHEMA = json.loads((ROOT / "data/schema.json").read_text(encoding="utf-8"))
FEATURES = list(SCHEMA["fields"])
NUMERIC = [n for n in FEATURES if SCHEMA["fields"][n]["kind"] == "number"]
CATEGORICAL = [n for n in FEATURES if n not in NUMERIC]
TARGET = SCHEMA["target"]
DATA_PATH = ROOT / "data" / SCHEMA["dataset"]


class FeatureValidationError(ValueError):
    def __init__(self, errors):
        self.errors = errors
        super().__init__("; ".join(f"{e.get('field', 'features')}: {e['message']}" for e in errors))


def validate_features(sample):
    errors, normalized, missing = [], {}, []
    if not isinstance(sample, dict):
        raise FeatureValidationError([{"code": "invalid_features", "message": "features phải là một object."}])
    for name, spec in SCHEMA["fields"].items():
        def error(code, message):
            errors.append({"code": code, "field": name, "message": message})
        if name not in sample:
            error("missing_field", "Thiếu trường bắt buộc; dùng null nếu không biết giá trị.")
            continue
        value = sample[name]
        if value is None:
            normalized[name] = None
            missing.append(name)
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            error("invalid_type", "Giá trị phải là số hoặc null.")
        elif not math.isfinite(value):
            error("invalid_number", "Giá trị phải hữu hạn.")
        elif spec["kind"] == "category":
            if value not in spec["values"]:
                error("invalid_category", f"Mã hợp lệ: {spec['values']}.")
            else:
                normalized[name] = int(value)
        elif value < spec.get("min", 0) or ("max" in spec and value > spec["max"]):
            error("invalid_number", "Giá trị ngoài miền cho phép.")
        elif spec.get("integer") and value != int(value):
            error("integer_required", "Giá trị phải là số nguyên.")
        else:
            normalized[name] = int(value) if spec.get("integer") else float(value)
    for name in sorted(set(sample) - set(FEATURES), key=str):
        errors.append({"code": "unexpected_field", "field": str(name), "message": "Trường không thuộc đầu vào model BRFSS."})
    if len(missing) == len(FEATURES):
        errors.append({"code": "empty_profile", "message": "Cần ít nhất một thông tin đầu vào."})
    if errors:
        raise FeatureValidationError(errors)
    return normalized, missing


class DiabetesMLP(nn.Module):
    def __init__(self, input_size, num_classes=4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128), nn.ReLU(), nn.Dropout(0.20),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def prepare_features(frame):
    # Zeros are valid BRFSS codes/counts. Only explicit missing values are missing.
    return frame.loc[:, FEATURES].astype(float)


def load_bundle(folder=None):
    folder = Path(folder) if folder else ROOT / "model"
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if (metadata["schema_version"] != SCHEMA["version"] or metadata["features"] != FEATURES
            or metadata["classes"] != SCHEMA["classes"]):
        raise ValueError("Saved model and BRFSS feature schema do not match")
    checkpoint = torch.load(folder / "diabetes_mlp.pt", map_location="cpu", weights_only=True)
    model = DiabetesMLP(checkpoint["input_size"], checkpoint["num_classes"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, joblib.load(folder / "preprocessing.joblib"), metadata


def predict_sample(sample, bundle=None):
    normalized, missing = validate_features(sample)
    model, preprocessing, metadata = bundle or load_bundle()
    x = preprocessing.transform(prepare_features(pd.DataFrame([normalized], columns=FEATURES)))
    with torch.inference_mode():
        scores = torch.softmax(model(torch.tensor(x, dtype=torch.float32)), dim=1)[0].numpy()
    predicted = int(np.argmax(scores))
    classes = metadata["classes"]
    return {"prediction": predicted, "label": classes[str(predicted)]["label"],
            "display_name": classes[str(predicted)]["display_name"],
            "model_score": float(scores[predicted]), "decision_method": "argmax_softmax",
            "class_scores": [{"class_id": i, **classes[str(i)], "score": float(score)} for i, score in enumerate(scores)],
            "missing_fields": missing, "label_mapping_status": metadata["label_mapping_status"],
            "note": "Educational four-class classification; softmax scores are not calibrated personal medical risk."}
