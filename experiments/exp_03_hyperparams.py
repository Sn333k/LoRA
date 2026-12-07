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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Eksperyment 03: Wpływ hiperparametrów LoRA i harmonogramu uczenia."
    )
    parser.add_argument("--model-name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--dataset", type=str, default="sst2")
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--eval-size", type=int, default=500)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument(
        "--target-modules",
        type=str,
        nargs="+",
        default=["query", "value"],
    )
    parser.add_argument(
        "--learning-rates",
        type=float,
        nargs="+",
        default=[1e-4, 3e-4, 5e-4],
    )
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[8.0, 16.0, 32.0],
    )
    parser.add_argument(
        "--dropouts",
        type=float,
        nargs="+",
        default=[0.0, 0.05, 0.1],
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[16],
    )
    parser.add_argument(
        "--schedulers",
        type=str,
        nargs="+",
        default=["linear", "cosine"],
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/tables/exp_03_hyperparams.csv"),
    )
    return parser.parse_args()


def _build_configurations(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Buduje listę konfiguracji hiperparametrów (z wariantem bazowym + skanami pojedynczych osi)."""
    base_lr = args.learning_rates[len(args.learning_rates) // 2]
    base_alpha = args.alphas[len(args.alphas) // 2]
    base_drop = args.dropouts[len(args.dropouts) // 2]
    base_bs = args.batch_sizes[0]
    base_sched = args.schedulers[0]

    configs: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()

    def add_cfg(axis: str, lr: float, alpha: float, drop: float, bs: int, sched: str) -> None:
        key = (lr, alpha, drop, bs, sched)
        if key not in seen:
            seen.add(key)
            configs.append(
                {
                    "sweep_axis": axis,
                    "learning_rate": lr,
                    "lora_alpha": alpha,
                    "lora_dropout": drop,
                    "batch_size": bs,
                    "scheduler_type": sched,
                }
            )

    add_cfg("baseline", base_lr, base_alpha, base_drop, base_bs, base_sched)
    for lr in args.learning_rates:
        add_cfg("learning_rate", lr, base_alpha, base_drop, base_bs, base_sched)
    for alpha in args.alphas:
        add_cfg("lora_alpha", base_lr, alpha, base_drop, base_bs, base_sched)
    for drop in args.dropouts:
        add_cfg("lora_dropout", base_lr, base_alpha, drop, base_bs, base_sched)
    for bs in args.batch_sizes:
        add_cfg("batch_size", base_lr, base_alpha, base_drop, bs, base_sched)
    for sched in args.schedulers:
        add_cfg("scheduler_type", base_lr, base_alpha, base_drop, base_bs, sched)

    return configs


def main() -> None:
    args = parse_args()
    X_train, y_train, X_eval, y_eval = load_classification_dataset(
        dataset_name=args.dataset,
        train_size=args.train_size,
        eval_size=args.eval_size,
        random_state=args.seeds[0],
    )

    configs = _build_configurations(args)
    target_modules_tuple = tuple(args.target_modules)
    records: list[dict[str, Any]] = []

    for idx, cfg in enumerate(configs, start=1):
        for seed in args.seeds:
            estimator = LoRATransformerClassifier(
                model_name=args.model_name,
                r=args.r,
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=cfg["lora_dropout"],
                target_modules=target_modules_tuple,
                learning_rate=cfg["learning_rate"],
                batch_size=cfg["batch_size"],
                scheduler_type=cfg["scheduler_type"],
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
                benchmark_latency=False,
            )
            metrics.update(
                {
                    "experiment": "exp_03_hyperparams",
                    "config_id": idx,
                    "sweep_axis": cfg["sweep_axis"],
                    "scheduler_type": cfg["scheduler_type"],
                    "dataset": args.dataset,
                    "train_size": len(X_train),
                    "eval_size": len(X_eval),
                    "target_modules": ",".join(target_modules_tuple),
                    "seed": seed,
                }
            )
            records.append(metrics)
            print(
                f"[cfg={idx:02d} ({cfg['sweep_axis']}) | lr={cfg['learning_rate']:.0e} | "
                f"alpha={cfg['lora_alpha']:.1f} | drop={cfg['lora_dropout']:.2f} | "
                f"bs={cfg['batch_size']} | sched={cfg['scheduler_type']} | seed={seed}] "
                f"acc={metrics['accuracy']:.4f} | f1={metrics['f1_macro']:.4f}"
            )

    df = save_results_table(records, args.output_csv)
    print(f"\nZapisano {len(df)} wierszy wyników do: {args.output_csv}")


if __name__ == "__main__":
    main()