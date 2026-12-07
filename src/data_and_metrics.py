from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src.sklearn_estimators import BaseTransformerClassifier
from src.utils import ResourceTracker


@dataclass(frozen=True)
class DatasetSpec:
    """Specyfikacja standardowego zbioru danych NLP do klasyfikacji."""

    hf_path: str
    hf_name: str | None
    train_split: str
    eval_split: str
    text_fields: tuple[str, ...]
    label_field: str = "label"
    description: str = ""


DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "sst2": DatasetSpec(
        hf_path="nyu-mll/glue",
        hf_name="sst2",
        train_split="train",
        eval_split="validation",
        text_fields=("sentence",),
        label_field="label",
        description="Binary sentiment classification (GLUE SST-2)",
    ),
    "mrpc": DatasetSpec(
        hf_path="nyu-mll/glue",
        hf_name="mrpc",
        train_split="train",
        eval_split="validation",
        text_fields=("sentence1", "sentence2"),
        label_field="label",
        description="Paraphrase detection on sentence pairs (GLUE MRPC)",
    ),
    "qnli": DatasetSpec(
        hf_path="nyu-mll/glue",
        hf_name="qnli",
        train_split="train",
        eval_split="validation",
        text_fields=("question", "sentence"),
        label_field="label",
        description="Question-answering NLI on sentence pairs (GLUE QNLI)",
    ),
    "ag_news": DatasetSpec(
        hf_path="fancyzhx/ag_news",
        hf_name=None,
        train_split="train",
        eval_split="test",
        text_fields=("text",),
        label_field="label",
        description="4-class topic classification (AG News)",
    ),
    "rotten_tomatoes": DatasetSpec(
        hf_path="cornell-movie-review-data/rotten_tomatoes",
        hf_name=None,
        train_split="train",
        eval_split="test",
        text_fields=("text",),
        label_field="label",
        description="Binary movie review sentiment (Rotten Tomatoes)",
    ),
}


def _extract_inputs_and_labels(
    split_data: Any,
    spec: DatasetSpec,
) -> tuple[list[Any], np.ndarray]:
    """Wyodrębnia wejścia X (tekst lub para tekstów) oraz wektor etykiet y."""
    valid_rows = [row for row in split_data if int(row[spec.label_field]) >= 0]

    if len(spec.text_fields) == 1:
        field = spec.text_fields[0]
        X = [str(row[field]) for row in valid_rows]
    elif len(spec.text_fields) == 2:
        f1, f2 = spec.text_fields
        X = [(str(row[f1]), str(row[f2])) for row in valid_rows]
    else:
        raise ValueError(f"Nieobsługiwana liczba pól tekstowych: {spec.text_fields}")

    y = np.asarray([int(row[spec.label_field]) for row in valid_rows], dtype=np.int64)
    return X, y


def _stratified_subsample(
    X: list[Any],
    y: np.ndarray,
    max_samples: int | None,
    random_state: int,
) -> tuple[list[Any], np.ndarray]:
    """Zwraca stratyfikowaną podpróbkę o zadanym rozmiarze max_samples."""
    if max_samples is None or max_samples <= 0 or max_samples >= len(X):
        return X, y

    indices = np.arange(len(X))
    selected_idx, _ = train_test_split(
        indices,
        train_size=max_samples,
        stratify=y,
        random_state=random_state,
    )
    X_sub = [X[int(i)] for i in selected_idx]
    y_sub = y[selected_idx]
    return X_sub, y_sub


def load_classification_dataset(
    dataset_name: str,
    train_size: int | None = None,
    eval_size: int | None = None,
    random_state: int = 42,
) -> tuple[list[Any], np.ndarray, list[Any], np.ndarray]:
    """Ładuje zbiór z DATASET_REGISTRY i zwraca (X_train, y_train, X_eval, y_eval)."""
    key = dataset_name.strip().lower()
    if key not in DATASET_REGISTRY:
        raise ValueError(
            f"Nieznany zbiór '{dataset_name}'. Dostępne zbiory: {sorted(DATASET_REGISTRY.keys())}"
        )

    spec = DATASET_REGISTRY[key]
    raw_ds = (
        load_dataset(spec.hf_path, spec.hf_name)
        if spec.hf_name is not None
        else load_dataset(spec.hf_path)
    )

    X_train, y_train = _extract_inputs_and_labels(raw_ds[spec.train_split], spec)
    X_eval, y_eval = _extract_inputs_and_labels(raw_ds[spec.eval_split], spec)

    X_train, y_train = _stratified_subsample(X_train, y_train, train_size, random_state)
    X_eval, y_eval = _stratified_subsample(X_eval, y_eval, eval_size, random_state)
    return X_train, y_train, X_eval, y_eval


def compute_classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """Oblicza zestaw metryk jakości klasyfikacji przy użyciu scikit-learn."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "f1_macro": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)),
    }

    if y_proba is not None and y_proba.ndim == 2:
        try:
            if y_proba.shape[1] == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_true_arr, y_proba[:, 1]))
            elif y_proba.shape[1] > 2:
                metrics["roc_auc"] = float(
                    roc_auc_score(y_true_arr, y_proba, multi_class="ovr", average="macro")
                )
        except ValueError:
            metrics["roc_auc"] = float("nan")

    return metrics


def measure_inference_latency(
    estimator: BaseTransformerClassifier,
    X_sample: Sequence[Any],
    warmup_runs: int = 2,
    timed_runs: int = 5,
) -> dict[str, float]:
    """Mierzy średnie opóźnienie inferencji (ms/próbkę) i przepustowość (próbki/s)."""
    n_samples = len(X_sample)
    if n_samples == 0:
        return {"latency_ms_per_sample": 0.0, "throughput_samples_per_sec": 0.0}

    for _ in range(max(0, warmup_runs)):
        _ = estimator.predict_proba(X_sample)

    run_durations: list[float] = []
    for _ in range(max(1, timed_runs)):
        with ResourceTracker(estimator.device_) as tracker:
            _ = estimator.predict_proba(X_sample)
        run_durations.append(tracker.elapsed_sec)

    mean_sec = float(np.mean(run_durations))
    return {
        "latency_ms_per_sample": (mean_sec * 1000.0) / n_samples,
        "throughput_samples_per_sec": n_samples / max(mean_sec, 1e-12),
    }


def evaluate_fitted_estimator(
    estimator: BaseTransformerClassifier,
    X_eval: Sequence[Any],
    y_eval: Sequence[Any],
    benchmark_latency: bool = True,
    latency_sample_size: int = 128,
) -> dict[str, Any]:
    """Kompleksowa ewaluacja wytrenowanego estymatora: jakość + pamięć + czas + inferencja."""
    y_proba = estimator.predict_proba(X_eval)
    y_pred = estimator.classes_[np.argmax(y_proba, axis=-1)]
    quality = compute_classification_metrics(y_eval, y_pred, y_proba)

    results: dict[str, Any] = {
        "adaptation_mode": estimator.adaptation_mode,
        "model_name": estimator.model_name,
        "r": estimator.r,
        "lora_alpha": estimator.lora_alpha,
        "lora_dropout": estimator.lora_dropout,
        "learning_rate": estimator.learning_rate,
        "batch_size": estimator.batch_size,
        "epochs": estimator.epochs,
        "trainable_params": int(estimator.trainable_params_),
        "total_params": int(estimator.total_params_),
        "trainable_ratio_pct": float(estimator.trainable_ratio_ * 100.0),
        "train_time_sec": float(estimator.train_time_sec_),
        "peak_vram_mb": float(estimator.peak_vram_mb_),
        "final_train_loss": float(estimator.history_[-1]["train_loss"]) if estimator.history_ else float("nan"),
        **quality,
    }

    if benchmark_latency and len(X_eval) > 0:
        subset = list(X_eval[: min(latency_sample_size, len(X_eval))])
        if estimator.adaptation_mode == "lora":
            # Mierzymy osobno wariant niescalony i scalony (merged)
            estimator.unmerge_adapters()
            unmerged_stats = measure_inference_latency(estimator, subset)

            estimator.merge_adapters()
            merged_stats = measure_inference_latency(estimator, subset)

            u_ms = unmerged_stats["latency_ms_per_sample"]
            m_ms = merged_stats["latency_ms_per_sample"]
            speedup_pct = ((u_ms - m_ms) / max(u_ms, 1e-12)) * 100.0

            results["latency_unmerged_ms"] = u_ms
            results["latency_merged_ms"] = m_ms
            results["merge_speedup_pct"] = speedup_pct
        else:
            stats = measure_inference_latency(estimator, subset)
            results["latency_unmerged_ms"] = stats["latency_ms_per_sample"]
            results["latency_merged_ms"] = stats["latency_ms_per_sample"]
            results["merge_speedup_pct"] = 0.0

    return results


def run_cv_benchmark(
    estimator: BaseTransformerClassifier,
    X: Sequence[Any],
    y: Sequence[Any],
    n_splits: int = 3,
    random_state: int = 42,
) -> dict[str, float]:
    """Uruchamia walidację krzyżową scikit-learn (StratifiedKFold + cross_validate)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = cross_validate(
        estimator,
        list(X),
        np.asarray(y),
        cv=cv,
        scoring=("accuracy", "f1_macro"),
        return_train_score=False,
        n_jobs=1,  # Bezpieczne dla GPU / pojedynczego akceleratora
    )
    return {
        "cv_accuracy_mean": float(np.mean(scores["test_accuracy"])),
        "cv_accuracy_std": float(np.std(scores["test_accuracy"])),
        "cv_f1_macro_mean": float(np.mean(scores["test_f1_macro"])),
        "cv_f1_macro_std": float(np.std(scores["test_f1_macro"])),
        "cv_fit_time_mean_sec": float(np.mean(scores["fit_time"])),
    }


def save_results_table(records: list[dict[str, Any]], output_csv: str | Path) -> pd.DataFrame:
    """Zapisuje listę słowników wyników do CSV i zwraca ramkę danych pandas."""
    path = Path(output_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(path, index=False)
    return df