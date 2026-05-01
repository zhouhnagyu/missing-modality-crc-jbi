"""Compile manuscript-ready tables from evaluation outputs."""
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _export_table(df: pd.DataFrame, name: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / f"{name}.csv", index=False)
    (output_dir / f"{name}.tex").write_text(df.to_latex(index=False, float_format="%.4f"), encoding="utf-8")


def main() -> None:
    results_dir = Path("evaluation/results")
    manuscript_tables = Path("manuscript/tables")
    summary_file = results_dir / "summary_table.csv"
    if summary_file.exists():
        _export_table(pd.read_csv(summary_file), "table_2_main_results", manuscript_tables)

    ablation_file = results_dir / "tcga_ablation_table.csv"
    if not ablation_file.exists():
        ablation_file = results_dir / "tcga_ablation.csv"
    if ablation_file.exists():
        _export_table(pd.read_csv(ablation_file), "table_3_ablation", manuscript_tables)

    robustness_file = results_dir / "tcga_robustness_table.csv"
    if not robustness_file.exists():
        robustness_file = results_dir / "tcga_robustness.csv"
    if robustness_file.exists():
        _export_table(pd.read_csv(robustness_file), "table_4_robustness", manuscript_tables)

    crossval_file = results_dir / "tcga_crossval.csv"
    if crossval_file.exists():
        _export_table(pd.read_csv(crossval_file), "table_tcga_crossval_detail", manuscript_tables)


if __name__ == "__main__":
    main()

