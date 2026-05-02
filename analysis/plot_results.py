"""Generate the figures used in the HBF write-endurance characterization.

Outputs land in analysis/figures/ as PNG and PDF.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import (
    DEFAULT_LIFETIME_YEARS,
    DEFAULT_NPE,
    SECONDS_PER_YEAR,
    add_write_multiple,
    break_even_capacity_gb,
    r_target_mbps,
)
from load_results import load_all

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

CONFIG_ORDER = ["short-short", "short-long", "long-short", "long-long"]
MODEL_ORDER = ["Llama-3.1-8B", "Llama-3.2-3B"]
MODEL_COLORS = {"Llama-3.1-8B": "#1f77b4", "Llama-3.2-3B": "#d62728"}
HATCHES = {False: "", True: "//"}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 130,
    "savefig.bbox": "tight",
})


def save(fig: plt.Figure, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    print(f"  wrote {FIG_DIR / name}.png")


def _grouped_bar(
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    out_name: str,
    log_y: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    n_cfg = len(CONFIG_ORDER)
    x = np.arange(n_cfg)
    bar_w = 0.18
    # 2 models * 2 prefix variants = 4 bars per config group.
    offsets = {
        ("Llama-3.1-8B", False): -1.5 * bar_w,
        ("Llama-3.1-8B", True): -0.5 * bar_w,
        ("Llama-3.2-3B", False):  0.5 * bar_w,
        ("Llama-3.2-3B", True):   1.5 * bar_w,
    }
    for (model, prefix), off in offsets.items():
        sub = df[(df["model"] == model) & (df["shared_prefix"] == prefix)]
        sub = sub.set_index("config").reindex(CONFIG_ORDER)
        label = f"{model}{' + prefix' if prefix else ''}"
        ax.bar(
            x + off,
            sub[metric].values,
            width=bar_w,
            color=MODEL_COLORS[model],
            edgecolor="black",
            linewidth=0.6,
            hatch=HATCHES[prefix],
            label=label,
            alpha=0.95 if not prefix else 0.78,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(CONFIG_ORDER)
    ax.set_xlabel("Input-Output configuration")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log_y:
        ax.set_yscale("log")
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 2.5)
    else:
        ymax = float(df[metric].max())
        ax.set_ylim(0, ymax * 1.25)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(ncol=2, frameon=False, loc="best")
    save(fig, out_name)
    plt.close(fig)


def plot_write_rate(df: pd.DataFrame) -> None:
    _grouped_bar(
        df,
        "kv_cache_write_rate_mbps",
        "Observed KV-cache write rate $R_{obs}$ (MB/s)",
        "KV-cache write rate by workload",
        "01_kv_write_rate",
    )


def plot_total_throughput(df: pd.DataFrame) -> None:
    _grouped_bar(
        df,
        "total_token_throughput",
        "Total token throughput (tok/s)",
        "End-to-end token throughput by workload",
        "02_total_throughput",
    )


def plot_kv_total(df: pd.DataFrame) -> None:
    _grouped_bar(
        df,
        "kv_cache_gb_written",
        "Total KV-cache bytes written (GB)",
        "Total KV-cache bytes written per 500-prompt run",
        "03_kv_total_written",
    )


def plot_ttft(df: pd.DataFrame) -> None:
    df2 = df.copy()
    df2["mean_ttft_s"] = df2["mean_ttft_ms"] / 1000.0
    _grouped_bar(
        df2,
        "mean_ttft_s",
        "Mean Time-To-First-Token (s)",
        "Mean TTFT — saturated arrival rate",
        "04_mean_ttft",
        log_y=True,
    )


def plot_mw_at_capacity(df: pd.DataFrame, capacity_gb: float = 1024.0) -> None:
    df2 = add_write_multiple(df, capacity_gb)
    metric = f"Mw@{int(capacity_gb)}GB"
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    n_cfg = len(CONFIG_ORDER)
    x = np.arange(n_cfg)
    bar_w = 0.18
    offsets = {
        ("Llama-3.1-8B", False): -1.5 * bar_w,
        ("Llama-3.1-8B", True): -0.5 * bar_w,
        ("Llama-3.2-3B", False):  0.5 * bar_w,
        ("Llama-3.2-3B", True):   1.5 * bar_w,
    }
    for (model, prefix), off in offsets.items():
        sub = df2[(df2["model"] == model) & (df2["shared_prefix"] == prefix)]
        sub = sub.set_index("config").reindex(CONFIG_ORDER)
        ax.bar(
            x + off,
            sub[metric].values,
            width=bar_w,
            color=MODEL_COLORS[model],
            edgecolor="black",
            linewidth=0.6,
            hatch=HATCHES[prefix],
            label=f"{model}{' + prefix' if prefix else ''}",
            alpha=0.95 if not prefix else 0.78,
        )
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label=r"$M_w = 1$")
    ax.set_xticks(x)
    ax.set_xticklabels(CONFIG_ORDER)
    ax.set_xlabel("Input-Output configuration")
    ax.set_ylabel(r"Write-multiple $M_w$")
    ax.set_title(
        rf"$M_w$ at $C={capacity_gb:g}$ GB, $N_{{PE}}=10^5$, $L_{{GPU}}=3$ yrs"
    )
    ymax = max(float(df2[metric].max()), 1.0)
    ax.set_ylim(0, ymax * 1.25)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(ncol=3, frameon=False, loc="best")
    save(fig, f"05_mw_at_{int(capacity_gb)}GB")
    plt.close(fig)


def plot_mw_vs_capacity(df: pd.DataFrame) -> None:
    """For each (model, config, prefix), plot M_w as a function of HBF capacity."""
    capacities = np.geomspace(64, 8192, 60)  # GB
    lifetime_s = DEFAULT_LIFETIME_YEARS * SECONDS_PER_YEAR
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    for ax, model in zip(axes, MODEL_ORDER):
        sub = df[df["model"] == model]
        for cfg in CONFIG_ORDER:
            for prefix in (False, True):
                row = sub[(sub["config"] == cfg) & (sub["shared_prefix"] == prefix)]
                if row.empty:
                    continue
                r_obs = row["kv_cache_write_rate_mbps"].iloc[0]
                rt = np.array(
                    [r_target_mbps(c, DEFAULT_NPE, lifetime_s) for c in capacities]
                )
                mw = r_obs / rt
                ls = "--" if prefix else "-"
                ax.plot(
                    capacities,
                    mw,
                    ls,
                    label=f"{cfg}{' (prefix)' if prefix else ''}",
                    linewidth=1.6,
                )
        ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("HBF capacity $C$ (GB)")
        ax.set_title(model)
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
    axes[0].set_ylabel(r"Write-multiple $M_w$")
    axes[1].legend(loc="upper right", ncol=1, frameon=False, bbox_to_anchor=(1.45, 1.0))
    fig.suptitle(
        rf"$M_w$ vs HBF capacity ($N_{{PE}}=10^5$, $L_{{GPU}}=3$ yrs).  Below the dotted line, HBF survives the GPU."
    )
    fig.tight_layout()
    save(fig, "06_mw_vs_capacity")
    plt.close(fig)


def plot_break_even_capacity(df: pd.DataFrame) -> None:
    df2 = df.copy()
    df2["break_even_C_gb"] = break_even_capacity_gb(df2["kv_cache_write_rate_mbps"])
    _grouped_bar(
        df2,
        "break_even_C_gb",
        r"Break-even capacity $C^\star$ (GB) where $M_w=1$",
        "Minimum HBF capacity to outlive a 3-year GPU at the observed write rate",
        "07_break_even_capacity",
    )


def plot_latency_panel(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, metric, ylabel, title in [
        (axes[0], "mean_ttft_ms", "Mean TTFT (ms)", "Time-to-first-token"),
        (axes[1], "mean_tpot_ms", "Mean TPOT (ms)", "Time-per-output-token"),
    ]:
        n_cfg = len(CONFIG_ORDER)
        x = np.arange(n_cfg)
        bar_w = 0.18
        offsets = {
            ("Llama-3.1-8B", False): -1.5 * bar_w,
            ("Llama-3.1-8B", True): -0.5 * bar_w,
            ("Llama-3.2-3B", False):  0.5 * bar_w,
            ("Llama-3.2-3B", True):   1.5 * bar_w,
        }
        for (model, prefix), off in offsets.items():
            sub = df[(df["model"] == model) & (df["shared_prefix"] == prefix)]
            sub = sub.set_index("config").reindex(CONFIG_ORDER)
            ax.bar(
                x + off,
                sub[metric].values,
                width=bar_w,
                color=MODEL_COLORS[model],
                edgecolor="black",
                linewidth=0.5,
                hatch=HATCHES[prefix],
                label=f"{model}{' + prefix' if prefix else ''}",
                alpha=0.95 if not prefix else 0.78,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(CONFIG_ORDER, rotation=10)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if metric == "mean_ttft_ms":
            ax.set_yscale("log")
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin, ymax * 2.5)
        else:
            ymax = float(df[metric].max())
            ax.set_ylim(0, ymax * 1.25)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
    axes[1].legend(ncol=1, frameon=False, loc="upper right")
    fig.suptitle("Tail latency under saturated arrival rate")
    fig.tight_layout()
    save(fig, "08_latency_panel")
    plt.close(fig)


def main() -> None:
    df = load_all()
    print(f"Loaded {len(df)} runs from {df['model'].nunique()} models")
    plot_write_rate(df)
    plot_total_throughput(df)
    plot_kv_total(df)
    plot_ttft(df)
    plot_latency_panel(df)
    plot_mw_at_capacity(df, capacity_gb=512)
    plot_mw_at_capacity(df, capacity_gb=1024)
    plot_mw_vs_capacity(df)
    plot_break_even_capacity(df)
    print(f"All figures saved under {FIG_DIR}")


if __name__ == "__main__":
    main()
