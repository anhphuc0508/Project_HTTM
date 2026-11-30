"""Train a four-class MLP on BRFSS 2023; keep train/validation/test separate."""
import argparse
import copy
import hashlib
import json
import random
from time import perf_counter
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from deep_learning.diabetes_model import (DiabetesMLP, FEATURES, NUMERIC, CATEGORICAL,
                                         ROOT, SCHEMA, TARGET, DATA_PATH, prepare_features, load_bundle)


COMPACT_FEATURES = ["SEX", "AGE", "BMI", "GEN_HLTH", "SMOK_STATUS", "EXER_STATUS", "HIGH_BP", "HIGH_CHOL"]
HEALTH_FEATURES = COMPACT_FEATURES + ["BP_MEDS", "CHOL_MEDS", "HAD_STROKE", "HAD_HEARTDISEASE"]


def compare_inputs(args):
    """Compare input sets on one grouped split without changing the active model."""
    full_fields = SCHEMA.get("source_fields", SCHEMA["fields"])
    profiles = {"full_26": list(full_fields), "health_12": HEALTH_FEATURES, "compact_8": COMPACT_FEATURES}
    frame = pd.read_csv(DATA_PATH)
    labels = frame[TARGET].to_numpy(dtype=np.int64)
    # Group by the smallest representation for every candidate. Equal compact
    # profiles cannot leak between train, validation and test in any comparison.
    groups = pd.util.hash_pandas_object(frame[COMPACT_FEATURES].astype(float), index=False).to_numpy()
    representatives = pd.DataFrame({"group": groups, "target": labels}).drop_duplicates("group")
    tr, te = train_test_split(representatives, test_size=0.2, stratify=representatives.target, random_state=args.seed)
    tr, va = train_test_split(tr, test_size=0.25, stratify=tr.target, random_state=args.seed)
    indices = {name: np.flatnonzero(np.isin(groups, part.group.to_numpy()))
               for name, part in (("train", tr), ("validation", va), ("test", te))}
    train, validation, test = (indices[name] for name in ("train", "validation", "test"))
    assert len(train) + len(validation) + len(test) == len(frame)
    assert not (set(groups[train]) & set(groups[validation]) or set(groups[train]) & set(groups[test])
                or set(groups[validation]) & set(groups[test]))
    counts = np.bincount(labels[train], minlength=4)
    weights = np.sqrt(len(train) / (4 * counts))
    runs = {}

    def measure(actual, scores):
        predicted = scores.argmax(1)
        return {"accuracy": float(accuracy_score(actual, predicted)),
                "f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
                "classification_report": classification_report(actual, predicted, labels=[0, 1, 2, 3], output_dict=True, zero_division=0),
                "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1, 2, 3]).tolist()}

    def score(run, rows):
        x = torch.tensor(run["preprocessing"].transform(frame.iloc[rows][run["features"]].astype(float)), dtype=torch.float32)
        with torch.inference_mode():
            return torch.cat([torch.softmax(run["model"](batch), dim=1) for batch in x.split(4096)]).numpy()

    print(json.dumps({"rows": len(frame), "split": {n: len(v) for n, v in indices.items()},
                      "grouping_features": COMPACT_FEATURES, "selection": "validation macro-F1 with recall and false-alarm safeguards"}), flush=True)
    for name, fields in profiles.items():
        started = perf_counter()
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        numeric = [n for n in fields if full_fields[n]["kind"] == "number"]
        categorical = [n for n in fields if n not in numeric]
        preprocessing = ColumnTransformer([
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                                  ("scaler", StandardScaler())]), numeric),
            ("categorical", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value=-1)),
                ("encoder", OneHotEncoder(categories=[[-1] + full_fields[n]["values"] for n in categorical],
                                          sparse_output=False, dtype=np.float32, handle_unknown="error"))]), categorical)
        ], sparse_threshold=0)
        x = frame[fields].astype(float)
        tx = torch.tensor(preprocessing.fit_transform(x.iloc[train]), dtype=torch.float32)
        vx = torch.tensor(preprocessing.transform(x.iloc[validation]), dtype=torch.float32)
        ty = torch.tensor(labels[train], dtype=torch.long)
        model = DiabetesMLP(tx.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
        best, best_f1, stale, best_epoch, history = None, -1, 0, 0, []
        for epoch in range(1, args.epochs + 1):
            model.train(); order = torch.randperm(len(tx)); total_loss = 0.0
            for batch in order.split(args.batch_size):
                optimizer.zero_grad(); loss = loss_fn(model(tx[batch]), ty[batch])
                loss.backward(); optimizer.step(); total_loss += float(loss.detach()) * len(batch)
            model.eval()
            with torch.inference_mode():
                logits = torch.cat([model(batch) for batch in vx.split(4096)])
                val_loss = float(nn.functional.cross_entropy(logits, torch.tensor(labels[validation], dtype=torch.long)))
                macro_f1 = f1_score(labels[validation], logits.argmax(1).numpy(), average="macro", zero_division=0)
            history.append({"epoch": epoch, "train_weighted_loss": total_loss / len(tx),
                            "validation_loss": val_loss, "validation_macro_f1": float(macro_f1)})
            print(f"{name} epoch {epoch}: validation_macro_f1={macro_f1:.5f}", flush=True)
            if macro_f1 > best_f1 + 1e-4:
                best, best_f1, stale, best_epoch = copy.deepcopy(model.state_dict()), macro_f1, 0, epoch
            else:
                stale += 1
            if stale >= 10: break
        model.load_state_dict(best); model.eval()
        run = {"features": fields, "model": model, "preprocessing": preprocessing, "history": history,
               "best_epoch": best_epoch, "encoded_features": tx.shape[1], "duration_s": perf_counter() - started}
        run["validation"] = measure(labels[validation], score(run, validation))
        runs[name] = run
        print(json.dumps({"candidate": name, "validation": {k: run["validation"][k] for k in ("accuracy", "f1", "balanced_accuracy")},
                          "seconds": round(run["duration_s"], 2)}), flush=True)
        del tx, vx, ty, x

    def quality_gate(candidate, baseline):
        # Predeclared acceptance conditions. A smaller form alone is insufficient.
        return {"macro_f1_not_lower": candidate["f1"] >= baseline["f1"],
                "balanced_accuracy_within_0_005": candidate["balanced_accuracy"] >= baseline["balanced_accuracy"] - 0.005,
                "accuracy_within_0_005": candidate["accuracy"] >= baseline["accuracy"] - 0.005,
                "diabetes_recall_within_0_01": candidate["classification_report"]["3"]["recall"] >= baseline["classification_report"]["3"]["recall"] - 0.01,
                "diabetes_precision_within_0_01": candidate["classification_report"]["3"]["precision"] >= baseline["classification_report"]["3"]["precision"] - 0.01}

    validation_gates = {name: quality_gate(run["validation"], runs["full_26"]["validation"])
                        for name, run in runs.items() if name != "full_26"}
    eligible = [name for name in ("compact_8", "health_12") if all(validation_gates[name].values())]
    selected = eligible[0] if eligible else "full_26"
    # Architecture and input-set selection finish before held-out test evaluation.
    baseline_scores = score(runs["full_26"], test)
    baseline_test = measure(labels[test], baseline_scores)
    selected_scores = score(runs[selected], test) if selected != "full_26" else baseline_scores
    selected_test = measure(labels[test], selected_scores)
    test_gate = quality_gate(selected_test, baseline_test)
    accepted = selected != "full_26" and all(test_gate.values())
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
        "data_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "split": {name: len(rows) for name, rows in indices.items()}, "grouping_features": COMPACT_FEATURES,
        "split_method": "60/20/20 stratified compact-feature groups, shared by all candidates",
        "split_differs_from_original_26_feature_run": True, "identical_compact_profiles_across_splits": 0,
        "candidates": {name: {"features": run["features"], "raw_feature_count": len(run["features"]),
            "encoded_feature_count": run["encoded_features"], "best_epoch": run["best_epoch"],
            "duration_s": run["duration_s"], "validation": run["validation"], "training_history": run["history"]}
            for name, run in runs.items()}, "validation_gates": validation_gates,
        "selected_on_validation": selected, "baseline_test": baseline_test, "selected_test": selected_test,
        "held_out_deployment_gate": test_gate, "compact_model_accepted": accepted,
        "deployment": "compact_candidate_requires_review" if accepted else "keep_original_model",
        "selection_note": "Only validation chooses the compact candidate; one held-out evaluation can veto deployment, with no further tuning.",
        "clinical_validation": False}
    results = ROOT / "results"
    (results / "input_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"selected_on_validation": selected, "compact_model_accepted": accepted,
                      "validation_gates": validation_gates, "test_gate": test_gate,
                      "baseline_test_macro_f1": baseline_test["f1"], "selected_test_macro_f1": selected_test["f1"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--compare-inputs", action="store_true", help="Compare 26/12/8 fields without changing the active model")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    if args.compare_inputs:
        compare_inputs(args)
        return
    frame = pd.read_csv(DATA_PATH)
    if set(frame[TARGET].unique()) != {0, 1, 2, 3}:
        raise ValueError("Expected four original DIABETES_STATUS codes")
    labels = frame[TARGET].to_numpy(dtype=np.int64)
    features = prepare_features(frame)
    # Identical inputs stay together, including inputs with conflicting targets.
    groups = pd.util.hash_pandas_object(features, index=False).to_numpy()
    representatives = pd.DataFrame({"group": groups, "target": labels}).drop_duplicates("group")
    tr, te = train_test_split(representatives, test_size=0.2, stratify=representatives.target, random_state=args.seed)
    tr, va = train_test_split(tr, test_size=0.25, stratify=tr.target, random_state=args.seed)
    train, validation, test = [np.flatnonzero(np.isin(groups, part.group.to_numpy())) for part in (tr, va, te)]
    assert sum(map(len, (train, validation, test))) == len(frame)
    assert not (set(groups[train]) & set(groups[test]) or set(groups[train]) & set(groups[validation])
                or set(groups[validation]) & set(groups[test]))
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value=-1)),
        ("encoder", OneHotEncoder(categories=[[-1] + SCHEMA["fields"][c]["values"] for c in CATEGORICAL],
                                   handle_unknown="error", sparse_output=False, dtype=np.float32))])
    preprocessing = ColumnTransformer([("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)], sparse_threshold=0)
    tx = torch.tensor(preprocessing.fit_transform(features.iloc[train]), dtype=torch.float32)
    vx = torch.tensor(preprocessing.transform(features.iloc[validation]), dtype=torch.float32)
    ty, vy = [torch.tensor(labels[i], dtype=torch.long) for i in (train, validation)]
    model = DiabetesMLP(tx.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    counts = np.bincount(labels[train], minlength=4)
    weights = np.sqrt(len(train) / (4 * counts))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    best, best_f1, stale, best_epoch, history = None, -1, 0, 0, []
    split = {"train": len(train), "validation": len(validation), "test": len(test)}
    print(json.dumps({"rows": len(frame), "raw_features": len(FEATURES), "encoded_features": tx.shape[1], "split": split}), flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order, train_loss = torch.randperm(len(tx)), 0.0
        for batch in order.split(args.batch_size):
            optimizer.zero_grad()
            loss = loss_fn(model(tx[batch]), ty[batch])
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * len(batch)
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(batch) for batch in vx.split(4096)])
            val_loss = float(nn.functional.cross_entropy(logits, vy))
            val_f1 = f1_score(vy.numpy(), logits.argmax(1).numpy(), average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_weighted_loss": train_loss / len(tx), "validation_loss": val_loss, "validation_macro_f1": val_f1})
        print(f"Epoch {epoch}: validation_macro_f1={val_f1:.4f} validation_loss={val_loss:.4f}", flush=True)
        if val_f1 > best_f1 + 1e-4:
            best, best_f1, stale, best_epoch = copy.deepcopy(model.state_dict()), val_f1, 0, epoch
        else:
            stale += 1
        if stale >= 10:
            break
    model.load_state_dict(best)
    model.eval()
    sx = torch.tensor(preprocessing.transform(features.iloc[test]), dtype=torch.float32)
    with torch.inference_mode():
        scores = torch.cat([torch.softmax(model(batch), dim=1) for batch in sx.split(4096)]).numpy()
    predictions, actual = scores.argmax(1), labels[test]
    model_dir, results = ROOT / "model", ROOT / "results"
    model_dir.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    checkpoint = model_dir / "diabetes_mlp.pt"
    torch.save({"state_dict": best, "features": FEATURES, "input_size": tx.shape[1], "num_classes": 4,
                "architecture": f"MLP {tx.shape[1]}-128-64-4"}, checkpoint)
    joblib.dump(preprocessing, model_dir / "preprocessing.joblib")
    metadata = {"trained_at_utc": datetime.now(timezone.utc).isoformat(), "schema_version": SCHEMA["version"],
        "architecture": f"MLP {tx.shape[1]}-128-64-4 with ReLU and dropout", "raw_feature_count": len(FEATURES),
        "encoded_feature_count": tx.shape[1], "framework": "PyTorch", "features": FEATURES, "target": TARGET,
        "classes": SCHEMA["classes"], "label_mapping_status": SCHEMA["label_mapping_status"],
        "decision_method": "argmax_softmax", "seed": args.seed, "best_epoch": best_epoch,
        "checkpoint_selection": "Highest validation macro-F1; patience 10. Test evaluated after selection.",
        "split": split, "split_method": "60/20/20 stratified feature-vector groups; identical inputs never cross splits",
        "all_rows_retained": True, "class_counts": {str(i): int((labels == i).sum()) for i in range(4)},
        "class_weights": weights.tolist(), "class_weight_method": "sqrt inverse training frequency",
        "data_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "preprocessing_sha256": hashlib.sha256((model_dir / "preprocessing.joblib").read_bytes()).hexdigest(),
        "dataset": "BRFSS 2023 cleaned CSV copied from Assignment_05/data/Diabetes/2023_BRFSS_CLEANED.csv",
        "source": SCHEMA["source_assignment"], "background_source": SCHEMA["background_source"],
        "limitations": ["Self-reported US survey data; not externally or clinically validated",
            "Rare outcome classes and missing/non-applicable survey responses limit reliability",
            "Single grouped split; survey weights and participant identifiers unavailable in cleaned file",
            "Class-reweighted softmax scores are not calibrated personal medical risk", SCHEMA["label_mapping_note"]],
        "preprocessing": "Exclude constant YEAR. Train-only numeric median + missing indicators + scaling; categorical missing=-1 + one-hot. Zero remains valid.",
        "feature_reference": {n: {"min": float(features.iloc[train][n].min()), "max": float(features.iloc[train][n].max())} for n in NUMERIC},
        "environment": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    reloaded, transform, _ = load_bundle()
    with torch.inference_mode():
        reload_scores = torch.softmax(reloaded(torch.tensor(transform.transform(features.iloc[test[:100]]), dtype=torch.float32)), dim=1).numpy()
    np.testing.assert_allclose(scores[:100], reload_scores, rtol=1e-5, atol=1e-7)
    binary = label_binarize(actual, classes=[0, 1, 2, 3])
    metrics = {"task": "four_class_DIABETES_STATUS", "accuracy": accuracy_score(actual, predictions),
        "balanced_accuracy": balanced_accuracy_score(actual, predictions), "f1": f1_score(actual, predictions, average="macro", zero_division=0),
        "f1_average": "macro", "weighted_f1": f1_score(actual, predictions, average="weighted", zero_division=0),
        "recall": recall_score(actual, predictions, average="macro", zero_division=0), "recall_average": "macro",
        "roc_auc": roc_auc_score(actual, scores, multi_class="ovr", average="macro"), "roc_auc_average": "macro_ovr",
        "average_precision": average_precision_score(binary, scores, average="macro"),
        "majority_baseline_accuracy": float(np.mean(actual == counts.argmax())),
        "confusion_matrix": confusion_matrix(actual, predictions, labels=[0, 1, 2, 3]).tolist(),
        "classification_report": classification_report(actual, predictions, labels=[0, 1, 2, 3], output_dict=True, zero_division=0),
        "class_order": [0, 1, 2, 3], "split": split, "best_epoch": best_epoch,
        "reload_predictions_match": True, "identical_inputs_across_splits": 0}
    (results / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (results / "split_indices.json").write_text(json.dumps({"train": train.tolist(), "validation": validation.tolist(), "test": test.tolist()}), encoding="utf-8")
    pd.DataFrame(history).to_csv(results / "training_history.csv", index=False)
    pd.DataFrame({"source_row": test, "actual": actual, "prediction": predictions,
                  **{f"score_{i}": scores[:, i] for i in range(4)}}).to_csv(results / "test_predictions.csv", index=False)
    # Public held-out example, not selected by whether the prediction was correct.
    row = features.iloc[test[0]]
    sample = {n: None if pd.isna(row[n]) else int(row[n]) if n in CATEGORICAL or SCHEMA["fields"][n].get("integer") else float(row[n]) for n in FEATURES}
    (ROOT / "data/sample_patient.json").write_text(json.dumps(sample, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([h["epoch"] for h in history], [h["validation_macro_f1"] for h in history])
    axes[0].set(xlabel="Epoch", ylabel="Validation macro-F1", title="BRFSS 2023 MLP")
    axes[1].imshow(metrics["confusion_matrix"], cmap="Blues")
    for i in range(4):
        for j in range(4):
            axes[1].text(j, i, str(metrics["confusion_matrix"][i][j]), ha="center", va="center")
    axes[1].set(xlabel="Predicted code", ylabel="Actual code", title="Held-out test confusion matrix", xticks=range(4), yticks=range(4))
    fig.tight_layout()
    fig.savefig(results / "evaluation.png", dpi=160)
    plt.close(fig)
    print(json.dumps({k: metrics[k] for k in ("accuracy", "f1", "recall", "roc_auc", "best_epoch", "reload_predictions_match")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
