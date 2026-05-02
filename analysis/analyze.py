"""Summarize benchmark results and compute the write-multiple metric M_w.

R_target = C * N_PE / L_GPU   (bytes / s, after unit conversion)
M_w      = R_obs / R_target

Defaults below assume:
    N_PE   = 100,000 P/E cycles
    L_GPU  = 3 years
HBF capacity C is left as a configurable parameter because the published
SanDisk HBF stack capacity (announced up to 4 TB per stack) is much larger
than typical HBM stacks; results are reported at several capacities.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from load_results import load_all

SECONDS_PER_YEAR = 365 * 24 * 3600
DEFAULT_NPE = 100_000
DEFAULT_LIFETIME_YEARS = 3
CAPACITIES_GB = [128, 256, 512, 1024, 2048, 4096]  # HBF capacity sweep


def r_target_mbps(capacity_gb: float, n_pe: int, lifetime_s: float) -> float:
    """Target sustained write rate in MB/s that exhausts P/E cycles at end-of-life."""
    capacity_mb = capacity_gb * 1024.0
    return capacity_mb * n_pe / lifetime_s


def add_write_multiple(
    df: pd.DataFrame,
    capacity_gb: float,
    n_pe: int = DEFAULT_NPE,
    lifetime_years: float = DEFAULT_LIFETIME_YEARS,
) -> pd.DataFrame:
    lifetime_s = lifetime_years * SECONDS_PER_YEAR
    rt = r_target_mbps(capacity_gb, n_pe, lifetime_s)
    out = df.copy()
    out[f"R_target_mbps@{int(capacity_gb)}GB"] = rt
    out[f"Mw@{int(capacity_gb)}GB"] = out["kv_cache_write_rate_mbps"] / rt
    return out


def break_even_capacity_gb(
    write_rate_mbps: float | np.ndarray,
    n_pe: int = DEFAULT_NPE,
    lifetime_years: float = DEFAULT_LIFETIME_YEARS,
) -> float | np.ndarray:
    """Smallest HBF capacity at which M_w == 1 for the given observed write rate."""
    lifetime_s = lifetime_years * SECONDS_PER_YEAR
    return write_rate_mbps * lifetime_s / n_pe / 1024.0  # GB


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--capacity-gb", type=float, default=1024.0)
    p.add_argument("--n-pe", type=int, default=DEFAULT_NPE)
    p.add_argument("--lifetime-years", type=float, default=DEFAULT_LIFETIME_YEARS)
    args = p.parse_args()

    df = load_all()
    df = add_write_multiple(df, args.capacity_gb, args.n_pe, args.lifetime_years)
    df["break_even_C_gb"] = break_even_capacity_gb(
        df["kv_cache_write_rate_mbps"], args.n_pe, args.lifetime_years
    )

    print("=" * 96)
    print("Write-endurance assumptions")
    print(f"  N_PE   = {args.n_pe:,}")
    print(f"  L_GPU  = {args.lifetime_years} years")
    print(f"  C      = {args.capacity_gb:g} GB")
    print(f"  R_target = {r_target_mbps(args.capacity_gb, args.n_pe, args.lifetime_years * SECONDS_PER_YEAR):.2f} MB/s")
    print("=" * 96)

    cols = [
        "model",
        "config",
        "shared_prefix",
        "kv_cache_write_rate_mbps",
        "kv_cache_gb_written",
        f"Mw@{int(args.capacity_gb)}GB",
        "break_even_C_gb",
    ]
    print(df[cols].to_string(index=False))

    print()
    print("Mw across capacities (rows = workload, cols = HBF capacity in GB):")
    sweep = df[["model", "config", "shared_prefix", "kv_cache_write_rate_mbps"]].copy()
    for c_gb in CAPACITIES_GB:
        sweep[f"{c_gb}GB"] = sweep["kv_cache_write_rate_mbps"] / r_target_mbps(
            c_gb, args.n_pe, args.lifetime_years * SECONDS_PER_YEAR
        )
    print(sweep.drop(columns=["kv_cache_write_rate_mbps"]).to_string(index=False))


if __name__ == "__main__":
    main()
