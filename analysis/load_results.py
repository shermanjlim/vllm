"""Load all benchmark JSON files in results_dir/ and return a tidy DataFrame.

Each filename encodes the experimental knobs:
    [3b_]?<input_len>-<output_len>_(prefix|noprefix).json
where the optional `3b_` prefix selects Llama-3.2-3B-Instruct (otherwise
Llama-3.1-8B-Instruct).  short = 128 tokens, long = 512 tokens.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results_dir"

FILENAME_RE = re.compile(
    r"^(?P<model>3b_)?(?P<inp>short|long)-(?P<out>short|long)_(?P<pfx>prefix|noprefix)\.json$"
)


def parse_filename(path: Path) -> dict:
    m = FILENAME_RE.match(path.name)
    if not m:
        raise ValueError(f"unexpected filename: {path.name}")
    return {
        "model": "Llama-3.2-3B" if m.group("model") else "Llama-3.1-8B",
        "input_len": m.group("inp"),
        "output_len": m.group("out"),
        "shared_prefix": m.group("pfx") == "prefix",
        "config": f"{m.group('inp')}-{m.group('out')}",
    }


def load_all(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    rows = []
    for path in sorted(results_dir.glob("*.json")):
        if not FILENAME_RE.match(path.name):
            continue  # skip files outside the synthetic length sweep
        meta = parse_filename(path)
        with path.open() as f:
            data = json.load(f)
        rows.append({**meta, **data, "_path": str(path)})
    df = pd.DataFrame(rows)

    # Derived columns useful for plotting / write-endurance analysis.
    df["kv_cache_gb_written"] = df["kv_cache_mb_written"] / 1024.0
    df["kv_write_bytes_per_token"] = (
        df["kv_cache_mb_written"] * 1024 * 1024
        / (df["total_input_tokens"] + df["total_output_tokens"])
    )
    # Workload "scenario" label for stable ordering in plots.
    cfg_order = ["short-short", "short-long", "long-short", "long-long"]
    df["config"] = pd.Categorical(df["config"], categories=cfg_order, ordered=True)
    df["scenario"] = df["config"].astype(str) + df["shared_prefix"].map(
        {True: " (prefix)", False: ""}
    )
    return df.sort_values(["model", "config", "shared_prefix"]).reset_index(drop=True)


if __name__ == "__main__":
    df = load_all()
    cols = [
        "model",
        "config",
        "shared_prefix",
        "duration",
        "output_throughput",
        "total_token_throughput",
        "kv_cache_write_rate_mbps",
        "kv_cache_mb_written",
        "mean_ttft_ms",
        "mean_tpot_ms",
    ]
    print(df[cols].to_string(index=False))
