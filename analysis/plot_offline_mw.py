"""Plot M_w vs GPU lifetime for the two offline runs (sharegpt, burstgpt).

For each workload we plot M_w on the y-axis against GPU lifetime on the
x-axis, with one line per flash technology (SLC: N_PE=1e5, MLC: N_PE=3e3).

R_target = C * N_PE / L_GPU
M_w      = R_obs / R_target
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyze import SECONDS_PER_YEAR, r_target_mbps

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results_dir"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

CAPACITY_GB = 20.0
LIFETIME_YEARS = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
TECHS = [
    ("SLC", 100_000, "#1f77b4", "o"),
    ("MLC", 3_000, "#d62728", "s"),
]

WORKLOADS = [
    ("sharegpt", "3b_sharegpt_offline.json", "ShareGPT (offline, 3B)"),
    ("burstgpt", "3b_burstgpt_offline.json", "BurstGPT (offline, 3B)"),
]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 130,
    "savefig.bbox": "tight",
})


def load_write_rate(path: Path) -> float:
    with path.open() as f:
        record = json.load(f)
    return float(record["kv_cache_write_rate_mbps"])


def plot_workload(name: str, json_name: str, title: str) -> None:
    r_obs = load_write_rate(RESULTS_DIR / json_name)

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for tech, npe, color, marker in TECHS:
        mw = np.array([
            r_obs / r_target_mbps(CAPACITY_GB, npe, L * SECONDS_PER_YEAR)
            for L in LIFETIME_YEARS
        ])
        ax.plot(
            LIFETIME_YEARS,
            mw,
            color=color,
            marker=marker,
            linewidth=1.8,
            markersize=7,
            label=rf"{tech} ($N_{{PE}}={npe:,}$)",
        )
        for L, m in zip(LIFETIME_YEARS, mw):
            ax.annotate(
                f"{m:.2f}",
                (L, m),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8,
                color=color,
            )

    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.2,
               label=r"$M_w = 1$")
    ax.set_yscale("log")
    ax.set_xlabel(r"GPU deployment lifetime $L_{GPU}$ (years)")
    ax.set_ylabel(r"Write-multiple $M_w$")
    ax.set_title(
        rf"{title}: $R_{{obs}}={r_obs:.1f}$ MB/s, $C={CAPACITY_GB:g}$ GB"
    )
    ax.set_xticks(LIFETIME_YEARS)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="best")

    out = FIG_DIR / f"09_mw_offline_{name}"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}")
    print(f"  wrote {out}.png   R_obs = {r_obs:.3f} MB/s")
    plt.close(fig)


def main() -> None:
    for name, json_name, title in WORKLOADS:
        plot_workload(name, json_name, title)
    print(f"All figures saved under {FIG_DIR}")


if __name__ == "__main__":
    main()
