"""Generate a cohort summary table from evaluation outputs."""
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    results_dir = Path("evaluation/results")
    rows = []
    for cohort in ["tcga", "cptac", "surgen"]:
        main_file = results_dir / f"{cohort}_main.csv"
        if not main_file.exists():
            continue
        row = pd.read_csv(main_file).iloc[0].to_dict()
        row["cohort"] = cohort
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(results_dir / "summary_table.csv", index=False)


if __name__ == "__main__":
    main()

