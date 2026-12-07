from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_is_fitted
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

from src.model_wrapper import build_sequence_classifier, merge_lora_weights, unmerge_lora_weights
from src.utils import ResourceTracker, count_parameters, resolve_device, set_seed


class _TextClassificationDataset(Dataset):
    """Lekki zbiór PyTorch obsługujący pojedyncze teksty oraz pary zdań."""

    def __init__(self, texts: Sequence[Any], labels: np.ndarray | None = None) -> None:
        self.texts = list(texts)
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {"text": self.texts[idx]}
        if self.labels is not None:
            item["label"] = int(self.labels[idx])
        return item


def _build_collate_fn(tokenizer: Any, max_length: int):
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        raw_texts = [row["text"] for row in batch]
        first = raw_texts[0]

        # Obsługa par zdań przekazywanych jako krotka/lista (text_a, text_b)
        if isinstance(first, (tuple, list)) and len(first) == 2:
            texts_a = [str(t[0]) for t in raw_texts]
            texts_b = [str(t[1]) for t in raw_texts]
            encoded = tokenizer(
                texts_a,
                texts_b,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
        else:
            encoded = tokenizer(
                [str(t) for t in raw_texts],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )

        if "label" in batch[0]:
            encoded["labels"] = torch.tensor([row["label"] for row in batch], dtype=torch.long)
        return encoded

    return collate_fn


class BaseTransformerClassifier(ClassifierMixin, BaseEstimator):
    """Bazowy klasyfikator Transformerowy w pełni zgodny z API scikit-learn."""

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        adaptation_mode: str = "lora",
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        target_modules: tuple[str, ...] | list[str] = ("query", "value"),
        train_bias: bool = False,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.01,
        batch_size: int = 16,
        epochs: int = 3,
        max_length: int = 128,
        warmup_ratio: float = 0.06,
        scheduler_type: str = "linear",
        max_grad_norm: float = 1.0,
        merge_for_inference: bool = True,
        device: str = "auto",
        random_state: int = 42,
    ) -> None:
        self.model_name = model_name
        self.adaptation_mode = adaptation_mode
        self.r = r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules
        self.train_bias = train_bias
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.max_length = max_length
        self.warmup_ratio = warmup_ratio
        self.scheduler_type = scheduler_type
        self.max_grad_norm = max_grad_norm
        self.merge_for_inference = merge_for_inference
        self.device = device
        self.random_state = random_state

    def _create_scheduler(self, optimizer: torch.optim.Optimizer, total_steps: int):
        warmup_steps = int(total_steps * self.warmup_ratio)
        stype = self.scheduler_type.strip().lower()
        if stype == "cosine":
            return get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        if stype == "linear":
            return get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        if stype == "constant":
            return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
        raise ValueError(f"Nieobsługiwany scheduler_type='{self.scheduler_type}'.")

    def fit(self, X: Sequence[Any], y: Sequence[Any]) -> BaseTransformerClassifier:
        set_seed(self.random_state)
        self.device_ = resolve_device(self.device)

        y_arr = np.asarray(y)
        if len(X) != len(y_arr):
            raise ValueError(f"Niezgodna liczba próbek X ({len(X)}) i etykiet y ({len(y_arr)}).")

        self.classes_ = unique_labels(y_arr)
        self.label_to_id_ = {label: idx for idx, label in enumerate(self.classes_)}
        y_encoded = np.array([self.label_to_id_[label] for label in y_arr], dtype=np.int64)

        self.tokenizer_ = AutoTokenizer.from_pretrained(self.model_name)
        self.model_, self.adapted_modules_ = build_sequence_classifier(
            model_name=self.model_name,
            num_labels=len(self.classes_),
            adaptation_mode=self.adaptation_mode,
            target_modules=self.target_modules,
            r=self.r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            train_bias=self.train_bias,
        )
        self.model_.to(self.device_)

        self.trainable_params_, self.total_params_ = count_parameters(self.model_)
        self.trainable_ratio_ = self.trainable_params_ / max(1, self.total_params_)

        dataset = _TextClassificationDataset(X, y_encoded)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=_build_collate_fn(self.tokenizer_, self.max_length),
        )

        trainable_parameters = [p for p in self.model_.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        total_steps = max(1, len(loader) * self.epochs)
        scheduler = self._create_scheduler(optimizer, total_steps)

        self.history_: list[dict[str, float]] = []
        self.is_merged_ = False

        with ResourceTracker(self.device_) as tracker:
            self.model_.train()
            for epoch in range(1, self.epochs + 1):
                epoch_loss = 0.0
                correct = 0
                seen = 0

                for batch in loader:
                    labels = batch.pop("labels").to(self.device_)
                    inputs = {k: v.to(self.device_) for k, v in batch.items()}

                    optimizer.zero_grad(set_to_none=True)
                    outputs = self.model_(**inputs, labels=labels)
                    loss = outputs.loss
                    loss.backward()

                    if self.max_grad_norm > 0.0:
                        nn.utils.clip_grad_norm_(trainable_parameters, self.max_grad_norm)

                    optimizer.step()
                    scheduler.step()

                    batch_n = labels.size(0)
                    epoch_loss += float(loss.item()) * batch_n
                    preds = torch.argmax(outputs.logits, dim=-1)
                    correct += int((preds == labels).sum().item())
                    seen += batch_n

                self.history_.append(
                    {
                        "epoch": float(epoch),
                        "train_loss": epoch_loss / max(1, seen),
                        "train_accuracy": correct / max(1, seen),
                    }
                )

        self.train_time_sec_ = tracker.elapsed_sec
        self.peak_vram_mb_ = tracker.peak_vram_mb

        if self.adaptation_mode == "lora" and self.merge_for_inference:
            self.merge_adapters()

        return self

    def merge_adapters(self) -> None:
        """Scala wagi adapterów LoRA z wagami bazowymi modelu."""
        check_is_fitted(self, ["model_", "classes_"])
        if self.adaptation_mode == "lora" and not self.is_merged_:
            merge_lora_weights(self.model_)
            self.is_merged_ = True

    def unmerge_adapters(self) -> None:
        """Rozdziela wagi adapterów LoRA od wag bazowych modelu."""
        check_is_fitted(self, ["model_", "classes_"])
        if self.adaptation_mode == "lora" and self.is_merged_:
            unmerge_lora_weights(self.model_)
            self.is_merged_ = False

    @torch.no_grad()
    def predict_proba(self, X: Sequence[Any]) -> np.ndarray:
        check_is_fitted(self, ["model_", "tokenizer_", "classes_"])
        self.model_.eval()

        dataset = _TextClassificationDataset(X)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size * 2,
            shuffle=False,
            collate_fn=_build_collate_fn(self.tokenizer_, self.max_length),
        )

        probs_list: list[np.ndarray] = []
        for batch in loader:
            inputs = {k: v.to(self.device_) for k, v in batch.items()}
            logits = self.model_(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_list.append(probs)

        if not probs_list:
            return np.empty((0, len(self.classes_)), dtype=np.float32)
        return np.vstack(probs_list)

    def predict(self, X: Sequence[Any]) -> np.ndarray:
        probs = self.predict_proba(X)
        indices = np.argmax(probs, axis=-1)
        return self.classes_[indices]


class LoRATransformerClassifier(BaseTransformerClassifier):
    """Estymator scikit-learn wykorzystujący metodę LoRA zaimplementowaną od podstaw."""

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        target_modules: tuple[str, ...] | list[str] = ("query", "value"),
        train_bias: bool = False,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.01,
        batch_size: int = 16,
        epochs: int = 3,
        max_length: int = 128,
        warmup_ratio: float = 0.06,
        scheduler_type: str = "linear",
        max_grad_norm: float = 1.0,
        merge_for_inference: bool = True,
        device: str = "auto",
        random_state: int = 42,
    ) -> None:
        super().__init__(
            model_name=model_name,
            adaptation_mode="lora",
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            train_bias=train_bias,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            epochs=epochs,
            max_length=max_length,
            warmup_ratio=warmup_ratio,
            scheduler_type=scheduler_type,
            max_grad_norm=max_grad_norm,
            merge_for_inference=merge_for_inference,
            device=device,
            random_state=random_state,
        )


class FullFineTuneClassifier(BaseTransformerClassifier):
    """Estymator scikit-learn wykonujący pełne dostrajanie (Full Fine-Tuning)."""

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        learning_rate: float = 3e-5,
        weight_decay: float = 0.01,
        batch_size: int = 16,
        epochs: int = 3,
        max_length: int = 128,
        warmup_ratio: float = 0.06,
        scheduler_type: str = "linear",
        max_grad_norm: float = 1.0,
        device: str = "auto",
        random_state: int = 42,
    ) -> None:
        super().__init__(
            model_name=model_name,
            adaptation_mode="full_ft",
            r=0,
            lora_alpha=0.0,
            lora_dropout=0.0,
            target_modules=(),
            train_bias=True,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            epochs=epochs,
            max_length=max_length,
            warmup_ratio=warmup_ratio,
            scheduler_type=scheduler_type,
            max_grad_norm=max_grad_norm,
            merge_for_inference=False,
            device=device,
            random_state=random_state,
        )


class FrozenEncoderClassifier(BaseTransformerClassifier):
    """Punkt bazowy (baseline): zamrożony enkoder + trenowalna głowica liniowa."""

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        learning_rate: float = 1e-3,
        weight_decay: float = 0.01,
        batch_size: int = 16,
        epochs: int = 3,
        max_length: int = 128,
        warmup_ratio: float = 0.06,
        scheduler_type: str = "linear",
        max_grad_norm: float = 1.0,
        device: str = "auto",
        random_state: int = 42,
    ) -> None:
        super().__init__(
            model_name=model_name,
            adaptation_mode="frozen_linear",
            r=0,
            lora_alpha=0.0,
            lora_dropout=0.0,
            target_modules=(),
            train_bias=True,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            epochs=epochs,
            max_length=max_length,
            warmup_ratio=warmup_ratio,
            scheduler_type=scheduler_type,
            max_grad_norm=max_grad_norm,
            merge_for_inference=False,
            device=device,
            random_state=random_state,
        )