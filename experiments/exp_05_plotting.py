from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _configure_publication_style() -> None:
    """Konfiguruje czytelny, publikacyjny styl wykresów w matplotlib."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    """Zapisuje figurę jednocześnie w formatach PDF i PNG (300 DPI)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in ("pdf", "png"):
        target = out_dir / f"{stem}.{ext}"
        fig.savefig(target, format=ext, bbox_inches="tight")
        saved.append(target)
    plt.close(fig)
    return saved


def _read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"[INFO] Pominięto wykres — brak pliku: {path}")
        return None
    df = pd.read_csv(path)
    if df.empty:
        print(f"[INFO] Pominięto wykres — pusty plik: {path}")
        return None
    return df


def plot_rank_ablation(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Wykres 1: Ablacja rzędu r — jakość (Macro F1) vs udział parametrów i VRAM."""
    agg = (
        df.groupby("r", as_index=False)
        .agg(
            f1_mean=("f1_macro", "mean"),
            f1_std=("f1_macro", "std"),
            acc_mean=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            param_ratio_mean=("trainable_ratio_pct", "mean"),
            vram_mean=("peak_vram_mb", "mean"),
        )
        .sort_values("r")
    )
    agg["f1_std"] = agg["f1_std"].fillna(0.0)
    agg["acc_std"] = agg["acc_std"].fillna(0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    x_pos = np.arange(len(agg))
    x_labels = [str(int(v)) for v in agg["r"]]

    ax1.errorbar(
        x_pos,
        agg["f1_mean"],
        yerr=agg["f1_std"],
        marker="o",
        linewidth=2.0,
        capsize=4,
        label="Macro F1",
    )
    ax1.errorbar(
        x_pos,
        agg["acc_mean"],
        yerr=agg["acc_std"],
        marker="s",
        linewidth=1.6,
        linestyle="-.",
        capsize=4,
        label="Accuracy",
    )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("Rząd adaptacji LoRA (r)")
    ax1.set_ylabel("Wynik (średnia ± std)")
    ax1.set_title("Jakość predykcji względem rzędu r")
    ax1.legend(loc="best")

    bars = ax2.bar(
        x_pos - 0.18,
        agg["param_ratio_mean"],
        width=0.36,
        label="Trenowalne parametry (%)",
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlabel("Rząd adaptacji LoRA (r)")
    ax2.set_ylabel("Udział trenowalnych parametrów (%)")
    ax2.set_title("Koszt parametrów i pamięci VRAM")

    ax2_twin = ax2.twinx()
    ax2_twin.spines["top"].set_visible(False)
    ax2_twin.plot(
        x_pos + 0.18,
        agg["vram_mean"],
        color="tab:red",
        marker="^",
        linewidth=1.8,
        label="Szczytowe VRAM (MB)",
    )
    ax2_twin.set_ylabel("Szczytowe VRAM (MB)", color="tab:red")
    ax2_twin.tick_params(axis="y", colors="tab:red")

    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")
    _ = bars  # zachowujemy czytelność odwołania

    fig.suptitle("Eksperyment 01: Ablacja rzędu r w LoRA", y=1.02)
    return _save_figure(fig, out_dir, "fig_01_rank_ablation")


def plot_target_modules(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Wykres 2: Porównanie zestawów warstw docelowych (jakość i liczba parametrów)."""
    group_col = "module_preset" if "module_preset" in df.columns else "target_modules"
    agg = (
        df.groupby(group_col, as_index=False)
        .agg(
            f1_mean=("f1_macro", "mean"),
            f1_std=("f1_macro", "std"),
            trainable_m=("trainable_params", lambda s: float(np.mean(s)) / 1e6),
        )
        .sort_values("trainable_m")
    )
    agg["f1_std"] = agg["f1_std"].fillna(0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    labels = agg[group_col].astype(str).tolist()
    y_pos = np.arange(len(labels))

    ax1.barh(
        y_pos,
        agg["f1_mean"],
        xerr=agg["f1_std"],
        capsize=4,
        height=0.55,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("Macro F1 (średnia ± std)")
    ax1.set_title("Jakość dla wybranych warstw docelowych")

    ax2.barh(
        y_pos,
        agg["trainable_m"],
        height=0.55,
        color="tab:orange",
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.set_xlabel("Trenowalne parametry (mln)")
    ax2.set_title("Liczba trenowalnych parametrów")

    fig.suptitle("Eksperyment 02: Wpływ wyboru warstw docelowych", y=1.02)
    return _save_figure(fig, out_dir, "fig_02_target_modules")


def plot_hyperparams(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Wykres 3: Wpływ wybranych hiperparametrów LoRA na Macro F1."""
    axes_specs: list[tuple[str, str, bool]] = [
        ("learning_rate", "Learning rate", True),
        ("lora_alpha", "Współczynnik lora_alpha", False),
        ("lora_dropout", "LoRA dropout", False),
        ("scheduler_type", "Harmonogram LR", False),
    ]
    available_specs = [(col, title, is_num) for col, title, is_num in axes_specs if col in df.columns]
    if not available_specs:
        return []

    n_panels = len(available_specs)
    ncols = 2
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.5, 4.0 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, (col, title, is_num) in enumerate(available_specs):
        ax = axes_flat[idx]
        sub = df[df["sweep_axis"] == col] if "sweep_axis" in df.columns else df
        if sub.empty:
            sub = df

        agg = sub.groupby(col, as_index=False).agg(
            f1_mean=("f1_macro", "mean"),
            f1_std=("f1_macro", "std"),
        )
        agg["f1_std"] = agg["f1_std"].fillna(0.0)

        if is_num:
            agg = agg.sort_values(col)
            x_vals = agg[col].astype(float).to_numpy()
            ax.errorbar(x_vals, agg["f1_mean"], yerr=agg["f1_std"], marker="o", capsize=4)
            if col == "learning_rate":
                ax.set_xscale("log")
        else:
            x_labels = agg[col].astype(str).tolist()
            x_pos = np.arange(len(x_labels))
            ax.bar(x_pos, agg["f1_mean"], yerr=agg["f1_std"], capsize=4, width=0.55)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_labels)

        ax.set_title(title)
        ax.set_ylabel("Macro F1")

    for j in range(len(available_specs), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Eksperyment 03: Wrażliwość na hiperparametry LoRA", y=1.01)
    return _save_figure(fig, out_dir, "fig_03_hyperparams")


def plot_datasets_bench(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Wykres 4: Porównanie metod (LoRA vs FFT vs Frozen) po zbiorach i skali próbek."""
    saved_paths: list[Path] = []
    method_col = "method" if "method" in df.columns else "adaptation_mode"
    methods_order = [m for m in ("lora", "full_ft", "frozen_linear") if m in df[method_col].unique()]
    if not methods_order:
        methods_order = sorted(df[method_col].astype(str).unique().tolist())

    # Panel A: Jakość po zbiorach danych i rozmiarze próbek
    datasets = sorted(df["dataset"].astype(str).unique().tolist())
    train_sizes = sorted(df["train_size"].astype(int).unique().tolist())

    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.2), squeeze=False)
    for d_idx, ds_name in enumerate(datasets):
        ax = axes[0, d_idx]
        sub_ds = df[df["dataset"].astype(str) == ds_name]
        for method in methods_order:
            sub_m = sub_ds[sub_ds[method_col].astype(str) == method]
            agg = (
                sub_m.groupby("train_size", as_index=False)
                .agg(f1_mean=("f1_macro", "mean"), f1_std=("f1_macro", "std"))
                .sort_values("train_size")
            )
            agg["f1_std"] = agg["f1_std"].fillna(0.0)
            ax.errorbar(
                agg["train_size"],
                agg["f1_mean"],
                yerr=agg["f1_std"],
                marker="o",
                linewidth=1.8,
                capsize=4,
                label=method,
            )
        ax.set_title(f"Zbiór: {ds_name}")
        ax.set_xlabel("Liczba przykładów treningowych (N)")
        if d_idx == 0:
            ax.set_ylabel("Macro F1 (średnia ± std)")
        if len(train_sizes) > 1 and max(train_sizes) / max(1, min(train_sizes)) >= 4:
            ax.set_xscale("log")
        ax.legend(loc="best")

    fig.suptitle("Eksperyment 04A: Jakość LoRA vs Full Fine-Tuning vs Frozen", y=1.02)
    saved_paths.extend(_save_figure(fig, out_dir, "fig_04a_datasets_quality"))

    # Panel B: Koszt obliczeniowy (czas treningu, VRAM, opóźnienie inferencji)
    cost_agg = (
        df.groupby(method_col, as_index=False)
        .agg(
            train_time=("train_time_sec", "mean"),
            vram_mb=("peak_vram_mb", "mean"),
            lat_unmerged=("latency_unmerged_ms", "mean"),
            lat_merged=("latency_merged_ms", "mean"),
        )
    )
    cost_agg["order"] = cost_agg[method_col].apply(
        lambda m: methods_order.index(m) if m in methods_order else len(methods_order)
    )
    cost_agg = cost_agg.sort_values("order")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.1))
    m_labels = cost_agg[method_col].astype(str).tolist()
    x_pos = np.arange(len(m_labels))

    ax1.bar(x_pos, cost_agg["train_time"], width=0.55)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(m_labels, rotation=15)
    ax1.set_ylabel("Czas treningu (s)")
    ax1.set_title("Średni czas treningu")

    ax2.bar(x_pos, cost_agg["vram_mb"], width=0.55, color="tab:orange")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(m_labels, rotation=15)
    ax2.set_ylabel("Szczytowe VRAM (MB)")
    ax2.set_title("Zużycie pamięci GPU")

    ax3.bar(x_pos - 0.18, cost_agg["lat_unmerged"], width=0.36, label="Przed scaleniem")
    ax3.bar(x_pos + 0.18, cost_agg["lat_merged"], width=0.36, label="Po scaleniu wag")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(m_labels, rotation=15)
    ax3.set_ylabel("Opóźnienie (ms / próbkę)")
    ax3.set_title("Opóźnienie inferencji")
    ax3.legend(loc="best")

    fig.suptitle("Eksperyment 04B: Koszt treningu, pamięci i inferencji", y=1.02)
    saved_paths.extend(_save_figure(fig, out_dir, "fig_04b_datasets_cost"))

    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Eksperyment 05: Generowanie publikacyjnych wykresów (PDF i PNG 300 DPI)."
    )
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _configure_publication_style()

    generated: list[Path] = []

    df_01 = _read_csv_if_exists(args.tables_dir / "exp_01_rank_ablation.csv")
    if df_01 is not None:
        generated.extend(plot_rank_ablation(df_01, args.figures_dir))

    df_02 = _read_csv_if_exists(args.tables_dir / "exp_02_target_modules.csv")
    if df_02 is not None:
        generated.extend(plot_target_modules(df_02, args.figures_dir))

    df_03 = _read_csv_if_exists(args.tables_dir / "exp_03_hyperparams.csv")
    if df_03 is not None:
        generated.extend(plot_hyperparams(df_03, args.figures_dir))

    df_04 = _read_csv_if_exists(args.tables_dir / "exp_04_datasets_bench.csv")
    if df_04 is not None:
        generated.extend(plot_datasets_bench(df_04, args.figures_dir))

    print(f"\nWygenerowano {len(generated)} plików wykresów w katalogu: {args.figures_dir}")
    for path in generated:
        print(f"  - {path}")


if __name__ == "__main__":
    main()