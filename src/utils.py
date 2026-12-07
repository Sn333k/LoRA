from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Ustawia ziarna losowe dla Pythona, NumPy oraz PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except AttributeError:
            pass


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Zwraca docelowe urządzenie obliczeniowe (cuda, mps lub cpu)."""
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str) and device.strip():
        target = device.strip().lower()
        if target == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(target)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Zwraca krotkę (trainable_params, total_params) dla zadanego modułu."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


@dataclass
class ResourceTracker:
    """Kontekst do pomiaru czasu wykonania oraz szczytowego zużycia pamięci GPU."""

    device: torch.device
    elapsed_sec: float = 0.0
    peak_vram_mb: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)
    _start_time: float = field(default=0.0, init=False, repr=False)

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()

    def __enter__(self) -> ResourceTracker:
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self._sync()
        self._start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._sync()
        self.elapsed_sec = time.perf_counter() - self._start_time
        if self.device.type == "cuda":
            peak_bytes = torch.cuda.max_memory_allocated(self.device)
            self.peak_vram_mb = peak_bytes / (1024**2)
        else:
            self.peak_vram_mb = 0.0