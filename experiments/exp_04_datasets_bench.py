from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.data_and_metrics import (
    evaluate_fitted_estimator,
    load_classification_dataset,
    run_cv_benchmark,
    save_results_table,
)
from src.sklearn_estimators import (
    BaseTransformerClassifier,
    FrozenEncoderClassifier,
    FullFineTuneClassifier,
    LoRATransformerClassifier,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Eksperyment 04: Benchmark LoRA vs Full Fine-Tuning vs Frozen Encoder."
    )
    parser.add_argument("--model-name", type=str, default="distilbert-base-uncased")
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=["sst2", "mrpc", "ag_news"],
    )
    parser.add_argument(
        "--train-sizes",
        type=int,
        nargs="+",
        default=[500, 2000],
    )
    parser.add_argument("--eval-size", type=int, default=500)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        type=str,
        nargs="+",
        default=["query", "value"],
    )
    parser.add_argument("--lora-lr", type=float, default=3e-4)
    parser.add_argument("--fft-lr", type=float, default=3e-5)
    parser.add_argument("--frozen-lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--cv-splits", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/tables/exp_04_datasets_bench.csv"),
    )
    return parser.parse_args()


def _create_methods(args: argparse.Namespace, seed: int) -> dict[str, BaseTransformerClassifier]:
    target_modules_tuple = tuple(args.target_modules)
    return {
        "lora": LoRATransformerClassifier(
            model_name=args.model_name,
            r=args.r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules_tuple,
            learning_rate=args.lora_lr,
            batch_size=args.batch_size,
            epochs=args.epochs,
            max_length=args.max_length,
            merge_for_inference=True,
            device=args.device,
            random_state=seed,
        ),
        "full_ft": FullFineTuneClassifier(
            model_name=args.model_name,
            learning_rate=args.fft_lr,
            batch_size=args.batch_size,
            epochs=args.epochs,
            max_length=args.max_length,
            device=args.device,
            random_state=seed,
        ),
        "frozen_linear": FrozenEncoderClassifier(
            model_name=args.model_name,
            learning_rate=args.frozen_lr,
            batch_size=args.batch_size,
            epochs=args.epochs,
            max_length=args.max_length,
            device=args.device,
            random_state=seed,
        ),
    }


def main() -> None:
    args = parse_args()
    records: list[dict[str, Any]] = []

    for dataset_name in args.datasets:
        for train_size in args.train_sizes:
            X_train, y_train, X_eval, y_eval = load_classification_dataset(
                dataset_name=dataset_name,
                train_size=train_size,
                eval_size=args.eval_size,
                random_state=args.seeds[0],
            )

            for seed in args.seeds:
                methods = _create_methods(args, seed=seed)
                for method_name, estimator in methods.items():
                    cv_stats = run_cv_benchmark(
                        estimator=estimator,
                        X=X_train,
                        y=y_train,
                        n_splits=args.cv_splits,
                        random_state=seed,
                    )

                    estimator.fit(X_train, y_train)
                    eval_metrics = evaluate_fitted_estimator(
                        estimator=estimator,
                        X_eval=X_eval,
                        y_eval=y_eval,
                        benchmark_latency=True,
                    )
                    eval_metrics.update(
                        {
                            "experiment": "exp_04_datasets_bench",
                            "method": method_name,
                            "dataset": dataset_name,
                            "train_size": len(X_train),
                            "eval_size": len(X_eval),
                            "seed": seed,
                            **cv_stats,
                        }
                    )
                    records.append(eval_metrics)
                    print(
                        f"[{dataset_name} | N={len(X_train):4d} | {method_name:13s} | seed={seed}] "
                        f"eval_acc={eval_metrics['accuracy']:.4f} | "
                        f"cv_acc={cv_stats['cv_accuracy_mean']:.4f}+/-{cv_stats['cv_accuracy_std']:.4f} | "
                        f"params={eval_metrics['trainable_ratio_pct']:.2f}% | "
                        f"vram={eval_metrics['peak_vram_mb']:.1f} MB | "
                        f"lat_merged={eval_metrics['latency_merged_ms']:.2f} ms"
                    )

    df = save_results_table(records, args.output_csv)
    print(f"\nZapisano {len(df)} wierszy wyników do: {args.output_csv}")


if __name__ == "__main__":
    main()