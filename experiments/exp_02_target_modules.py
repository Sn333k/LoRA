from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.data_and_metrics import (
    evaluate_fitted_estimator,
    load_classification_dataset,
    save_results_table,
)
from src.sklearn_estimators import LoRATransformerClassifier


MODULE_SETS: dict[str, tuple[str, ...]] = {
    "qv_only": ("query", "value"),
    "qkv_only": ("query", "key", "value"),
    "attn_all": ("query", "key", "value", "output"),
    "attn_plus_ffn": ("query", "key", "value", "output", "ffn"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Eksperyment 02: Wpływ wyboru warstw docelowych w metodzie LoRA."
    )
    parser.add_argument("--model-name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--dataset", type=str, default="sst2")
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--eval-size", type=int, default=500)
    parser.add_argument(
        "--presets",
        type=str,
        nargs="+",
        default=list(MODULE_SETS.keys()),
        choices=list(MODULE_SETS.keys()),
    )
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/tables/exp_02_target_modules.csv"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    X_train, y_train, X_eval, y_eval = load_classification_dataset(
        dataset_name=args.dataset,
        train_size=args.train_size,
        eval_size=args.eval_size,
        random_state=args.seeds[0],
    )

    records: list[dict[str, Any]] = []

    for preset_name in args.presets:
        target_modules = MODULE_SETS[preset_name]
        for seed in args.seeds:
            estimator = LoRATransformerClassifier(
                model_name=args.model_name,
                r=args.r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=target_modules,
                learning_rate=args.learning_rate,
                batch_size=args.batch_size,
                epochs=args.epochs,
                max_length=args.max_length,
                merge_for_inference=True,
                device=args.device,
                random_state=seed,
            )
            estimator.fit(X_train, y_train)
            metrics = evaluate_fitted_estimator(
                estimator=estimator,
                X_eval=X_eval,
                y_eval=y_eval,
                benchmark_latency=True,
            )
            metrics.update(
                {
                    "experiment": "exp_02_target_modules",
                    "dataset": args.dataset,
                    "train_size": len(X_train),
                    "eval_size": len(X_eval),
                    "module_preset": preset_name,
                    "target_modules": ",".join(target_modules),
                    "adapted_layer_count": len(estimator.adapted_modules_),
                    "seed": seed,
                }
            )
            records.append(metrics)
            print(
                f"[preset={preset_name:13s} | layers={len(estimator.adapted_modules_):2d} | seed={seed}] "
                f"acc={metrics['accuracy']:.4f} | f1={metrics['f1_macro']:.4f} | "
                f"trainable={metrics['trainable_params']:,} ({metrics['trainable_ratio_pct']:.2f}%) | "
                f"vram={metrics['peak_vram_mb']:.1f} MB"
            )

    df = save_results_table(records, args.output_csv)
    print(f"\nZapisano {len(df)} wierszy wyników do: {args.output_csv}")


if __name__ == "__main__":
    main()