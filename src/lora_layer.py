from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Warstwa liniowa z niskorangową adaptacją LoRA zaimplementowana od podstaw.

    Oblicza:
        y = x @ W_0^T + b + (scaling) * (lora_dropout(x) @ lora_A^T @ lora_B^T)
    gdzie scaling = lora_alpha / r (dla r > 0).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        bias: bool = True,
        train_bias: bool = False,
        fan_in_fan_out: bool = False,
    ) -> None:
        super().__init__()
        if r < 0:
            raise ValueError(f"Parametr r musi być >= 0, otrzymano: {r}")
        if lora_dropout < 0.0 or lora_dropout >= 1.0:
            raise ValueError(f"lora_dropout musi należeć do przedziału [0.0, 1.0), otrzymano: {lora_dropout}")

        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.lora_alpha = float(lora_alpha)
        self.train_bias = train_bias
        self.fan_in_fan_out = fan_in_fan_out
        self.merged = False

        # Bazowa warstwa liniowa - domyślnie zamrożona.
        # Uwaga: w PyTorch nn.Linear przechowuje weight w kształcie (out_features, in_features).
        self.weight = nn.Parameter(torch.empty((out_features, in_features)))
        self.weight.requires_grad = False

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
            self.bias.requires_grad = train_bias
        else:
            self.register_parameter("bias", None)

        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        if self.r > 0:
            # lora_A: (r, in_features) -> inicjalizacja Kaiming uniform
            # lora_B: (out_features, r) -> inicjalizacja zerami, aby delta_W = 0 na starcie
            self.lora_A = nn.Parameter(torch.empty((r, in_features)))
            self.lora_B = nn.Parameter(torch.empty((out_features, r)))
            self.scaling = self.lora_alpha / self.r
            self.reset_lora_parameters()
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)
            self.scaling = 0.0

        self.reset_base_parameters()

    def reset_base_parameters(self) -> None:
        """Inicjalizuje bazowe wagi i bias zgodnie ze standardem nn.Linear."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def reset_lora_parameters(self) -> None:
        """Inicjalizuje macierze niskiego rzędu A i B zgodnie ze specyfikacją LoRA."""
        if self.r <= 0 or self.lora_A is None or self.lora_B is None:
            return
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def _compute_delta_weight(self) -> torch.Tensor:
        """Zwraca macierz przyrostu wag delta_W o kształcie (out_features, in_features)."""
        if self.r <= 0 or self.lora_A is None or self.lora_B is None:
            return torch.zeros_like(self.weight)
        # (out_features, r) @ (r, in_features) -> (out_features, in_features)
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        if self.fan_in_fan_out:
            delta_w = delta_w.t()
        return delta_w

    def merge_weights(self) -> None:
        """Scala wagi LoRA do bazowej macierzy self.weight (tryb szybkiej inferencji)."""
        if self.r <= 0 or self.merged:
            return
        delta_w = self._compute_delta_weight().to(
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        with torch.no_grad():
            self.weight.add_(delta_w)
        self.merged = True

    def unmerge_weights(self) -> None:
        """Odejmuje wagi LoRA od self.weight, przywracając rozdzieloną postać wag."""
        if self.r <= 0 or not self.merged:
            return
        delta_w = self._compute_delta_weight().to(
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        with torch.no_grad():
            self.weight.sub_(delta_w)
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Przebieg w przód dla warstwy bazowej oraz (jeśli niescalona) ścieżki LoRA."""
        if self.merged or self.r <= 0 or self.lora_A is None or self.lora_B is None:
            return F.linear(x, self.weight, bias=self.bias)

        base_out = F.linear(x, self.weight, bias=self.bias)
        dropped_x = self.lora_dropout(x)

        # x: (..., in_features) -> dropped_x @ lora_A^T: (..., r) -> @ lora_B^T: (..., out_features)
        lora_out = F.linear(F.linear(dropped_x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

    @classmethod
    def from_linear(
        cls,
        linear_layer: nn.Linear,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        train_bias: bool = False,
    ) -> LoRALinear:
        """Tworzy warstwę LoRALinear na bazie istniejącej warstwy nn.Linear, kopiując jej wagi."""
        has_bias = linear_layer.bias is not None
        lora_layer = cls(
            in_features=linear_layer.in_features,
            out_features=linear_layer.out_features,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias=has_bias,
            train_bias=train_bias,
            fan_in_fan_out=False,
        )
        with torch.no_grad():
            lora_layer.weight.copy_(linear_layer.weight)
            if has_bias and lora_layer.bias is not None and linear_layer.bias is not None:
                lora_layer.bias.copy_(linear_layer.bias)

        lora_layer.to(
            device=linear_layer.weight.device,
            dtype=linear_layer.weight.dtype,
        )
        return lora_layer

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, lora_alpha={self.lora_alpha}, scaling={self.scaling:.4f}, "
            f"merged={self.merged}"
        )