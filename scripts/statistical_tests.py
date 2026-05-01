"""Compute lightweight statistical summaries for result tables."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def paired_t_test(x: np.ndarray, y: np.ndarray) -> float:
    try:
        from scipy.stats import ttest_rel

        return float(ttest_rel(x, y, nan_policy="omit").pvalue)
    except Exception:
        return float("nan")


def bootstrap_ci(values: np.ndarray, n_bootstrap: int = 1000) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(42)
    means = []
    for _ in range(n_bootstrap):
        sample = rng.choice(values, size=len(values), replace=True)
        means.append(sample.mean())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--metric", type=str, default="c_index")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    output = Path(args.input).with_name(Path(args.input).stem + "_stats.csv")
    rows = []
    if "variant" in df.columns:
        reference = df[df["variant"] == "full_model"][args.metric].to_numpy()
        for variant, group in df.groupby("variant"):
            values = group[args.metric].to_numpy()
            ci_low, ci_high = bootstrap_ci(values)
            rows.append({
                "variant": variant,
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values)),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "p_value_vs_full": paired_t_test(values, reference) if len(reference) == len(values) else float("nan"),
            })
    else:
        values = df[args.metric].to_numpy()
        ci_low, ci_high = bootstrap_ci(values)
        rows.append({
            "metric": args.metric,
            "mean": float(np.nanmean(values)),
            "std": float(np.nanstd(values)),
            "ci_low": ci_low,
            "ci_high": ci_high,
        })
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    main()

