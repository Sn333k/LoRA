from __future__ import annotations

from collections.abc import Iterable, Sequence
import torch.nn as nn
from transformers import AutoConfig, AutoModelForSequenceClassification

from src.lora_layer import LoRALinear


# Mapowanie uniwersalnych nazw ról w Transformerze na typowe nazwy warstw w HuggingFace
TARGET_MODULE_ALIASES: dict[str, tuple[str, ...]] = {
    "query": ("query", "q_proj", "q_lin", "query_proj"),
    "key": ("key", "k_proj", "k_lin", "key_proj"),
    "value": ("value", "v_proj", "v_lin", "value_proj"),
    "output": ("attention.output.dense", "out_proj", "o_proj", "out_lin"),
    "ffn": ("intermediate.dense", "output.dense", "lin1", "lin2", "fc1", "fc2"),
}

CLASSIFIER_HEAD_KEYWORDS: tuple[str, ...] = ("classifier", "score", "pre_classifier")


def resolve_target_suffixes(target_modules: Sequence[str]) -> tuple[str, ...]:
    """Rozwija aliasy (np. 'query', 'value', 'ffn') do konkretnych sufiksów warstw."""
    expanded: list[str] = []
    for item in target_modules:
        key = item.strip()
        if key in TARGET_MODULE_ALIASES:
            expanded.extend(TARGET_MODULE_ALIASES[key])
        else:
            expanded.append(key)
    # Zachowujemy kolejność bez duplikatów
    return tuple(dict.fromkeys(expanded))


def _is_classifier_head(module_name: str) -> bool:
    parts = module_name.split(".")
    return any(part in CLASSIFIER_HEAD_KEYWORDS for part in parts)


def _matches_target(module_name: str, suffixes: tuple[str, ...]) -> bool:
    if _is_classifier_head(module_name):
        return False
    # Wykluczamy warstwę wyjściową bloku FFN, jeśli użytkownik wybrał wyłącznie 'output' atencji
    return any(
        module_name == suffix or module_name.endswith(f".{suffix}")
        for suffix in suffixes
    )


def inject_lora_adapters(
    model: nn.Module,
    target_modules: Sequence[str] = ("query", "value"),
    r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.05,
    train_bias: bool = False,
) -> list[str]:
    """Zamraża model bazowy i zastępuje wskazane warstwy nn.Linear warstwami LoRALinear.

    Zwraca listę nazw zmodyfikowanych modułów.
    """
    for param in model.parameters():
        param.requires_grad = False

    suffixes = resolve_target_suffixes(target_modules)
    replaced_modules: list[str] = []

    # Zbieramy pary (rodzic, nazwa_dziecka, pełna_nazwa, moduł) przed modyfikacją drzewa
    replacements: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, module in model.named_modules():
        if isinstance(module, nn.Linear) and _matches_target(full_name, suffixes):
            if "." in full_name:
                parent_name, child_name = full_name.rsplit(".", 1)
                parent_module = model.get_submodule(parent_name)
            else:
                child_name = full_name
                parent_module = model
            replacements.append((parent_module, child_name, full_name, module))

    if not replacements:
        raise ValueError(
            f"Nie znaleziono żadnych warstw nn.Linear pasujących do target_modules={list(target_modules)} "
            f"(rozwinięte do: {suffixes})."
        )

    for parent_module, child_name, full_name, linear_layer in replacements:
        lora_layer = LoRALinear.from_linear(
            linear_layer=linear_layer,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            train_bias=train_bias,
        )
        setattr(parent_module, child_name, lora_layer)
        replaced_modules.append(full_name)

    # Odblokowujemy głowicę klasyfikacyjną zadania
    for full_name, module in model.named_modules():
        if _is_classifier_head(full_name):
            for param in module.parameters():
                param.requires_grad = True

    return replaced_modules


def merge_lora_weights(model: nn.Module) -> int:
    """Scala wszystkie warstwy LoRALinear w modelu do bazowych wag."""
    merged_count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear) and not module.merged:
            module.merge_weights()
            merged_count += 1
    return merged_count


def unmerge_lora_weights(model: nn.Module) -> int:
    """Przywraca rozdzieloną postać wag we wszystkich warstwach LoRALinear."""
    unmerged_count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear) and module.merged:
            module.unmerge_weights()
            unmerged_count += 1
    return unmerged_count


def build_sequence_classifier(
    model_name: str,
    num_labels: int,
    adaptation_mode: str = "lora",
    target_modules: Iterable[str] = ("query", "value"),
    r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.05,
    train_bias: bool = False,
) -> tuple[nn.Module, list[str]]:
    """Buduje model klasyfikacji sekwencji w jednym z 3 trybów:
    - 'lora': zamrożony enkoder + wstrzyknięte warstwy LoRALinear + trenowalna głowica,
    - 'full_ft': pełne dostrajanie wszystkich parametrów modelu,
    - 'frozen_linear': zamrożony enkoder + trenowalna wyłącznie głowica klasyfikacyjna.
    """
    config = AutoConfig.from_pretrained(model_name, num_labels=num_labels)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, config=config)

    mode = adaptation_mode.strip().lower()
    if mode == "lora":
        replaced = inject_lora_adapters(
            model=model,
            target_modules=tuple(target_modules),
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            train_bias=train_bias,
        )
        return model, replaced

    if mode == "full_ft":
        for param in model.parameters():
            param.requires_grad = True
        return model, []

    if mode == "frozen_linear":
        for param in model.parameters():
            param.requires_grad = False
        for full_name, module in model.named_modules():
            if _is_classifier_head(full_name):
                for param in module.parameters():
                    param.requires_grad = True
        return model, []

    raise ValueError(
        f"Nieznany adaptation_mode='{adaptation_mode}'. "
        "Dostępne tryby: 'lora', 'full_ft', 'frozen_linear'."
    )