"""Wrap the existing saved neural network; no fitting occurs during a request."""
import hashlib
import json
from threading import Lock
from deep_learning.diabetes_model import ROOT, load_bundle, predict_sample
from multiagent.agents.base import Agent
from multiagent.contracts import AgentResult


class DLPredictionAgent(Agent):
    name = "DLPredictionAgent"

    def __init__(self, bundle_loader=load_bundle):
        self.bundle_loader = bundle_loader
        self.bundle = None
        self.lock = Lock()

    def execute(self, payload):
        with self.lock:
            if self.bundle is None:
                bundle = self.bundle_loader()
                metadata = bundle[2]
                actual = hashlib.sha256((ROOT / "model/diabetes_mlp.pt").read_bytes()).hexdigest()
                if actual != metadata["model_sha256"]:
                    raise ValueError("Model artifact hash mismatch")
                self.bundle = bundle
                preprocessing_hash = hashlib.sha256((ROOT / "model/preprocessing.joblib").read_bytes()).hexdigest()
                if preprocessing_hash != metadata["preprocessing_sha256"]:
                    raise ValueError("Preprocessing artifact hash mismatch")
                self.version = "brfss2023-mlp-" + actual[:12]
        result = predict_sample(payload["features"], self.bundle)
        metadata = self.bundle[2]
        result.update({"model_version": self.version, "model_sha256": metadata["model_sha256"],
                       "architecture": metadata["architecture"], "dataset": metadata["dataset"],
                       "feature_order": metadata["features"], "limitations": metadata["limitations"],
                       "clinical_validation": False})
        metrics = json.loads((ROOT / "results/model_metrics.json").read_text(encoding="utf-8"))
        result["test_metrics"] = {key: metrics[key] for key in ("accuracy", "roc_auc", "f1", "recall")}
        result["test_metric_averages"] = {"f1": "macro", "recall": "macro", "roc_auc": "macro_ovr"}
        return AgentResult(payload=result, evidence=[{"kind": "model_artifact", "sha256": metadata["model_sha256"]}])
