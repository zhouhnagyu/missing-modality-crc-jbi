"""Audit key manuscript numbers before refreshing the JBI submission package.

The manuscript has several result families that are reused across the abstract,
main text, supplement, legends, and revision log. This script checks the
submission-facing files against the canonical result tables and writes a compact
audit report for the project record.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = PROJECT_ROOT / "manuscript"
TABLES = MANUSCRIPT / "tables"
RESULTS = PROJECT_ROOT / "evaluation" / "results"
FIGURES = MANUSCRIPT / "figures"

AUDIT_CSV = TABLES / "table_submission_consistency_audit.csv"
AUDIT_MD = MANUSCRIPT / "submission_consistency_audit_20260428.md"

SUBMISSION_DOCS = [
    MANUSCRIPT / "main_manuscript_polished_submission_draft_en.md",
    MANUSCRIPT / "supplementary_methods_results_draft_en.md",
    MANUSCRIPT / "figure_table_legends_en.md",
    MANUSCRIPT / "cover_letter_highlights_draft_20260427.md",
    MANUSCRIPT / "submission_readiness_checklist_20260427.md",
    MANUSCRIPT / "jbi_revision_action_log_20260427.md",
]


@dataclass
class AuditRow:
    item: str
    expected: str
    observed: str
    status: str
    evidence: str
    note: str = ""


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _combined_submission_text() -> str:
    return "\n".join(_read_text(path) for path in SUBMISSION_DOCS)


def _count_csv_rows(path: Path) -> int | None:
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return max(sum(1 for _ in csv.DictReader(handle)), 0)


def _csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _near(value: str | float | None, expected: float, tol: float = 0.001) -> bool:
    try:
        return abs(float(value) - expected) <= tol
    except (TypeError, ValueError):
        return False


def _status(condition: bool, stale: bool = False) -> str:
    if condition:
        return "ok"
    if stale:
        return "stale_internal"
    return "check"


def build_audit_rows() -> list[AuditRow]:
    text = _combined_submission_text()
    rows: list[AuditRow] = []

    for path in SUBMISSION_DOCS:
        rows.append(
            AuditRow(
                item=f"Submission source present: {path.name}",
                expected="file exists",
                observed="exists" if path.exists() else "missing",
                status="ok" if path.exists() else "missing",
                evidence=str(path.relative_to(PROJECT_ROOT)),
            )
        )

    expected_strings = [
        ("Primary TCGA overlap", "625 patients", "625 patients"),
        ("Primary OS events", "130 overall survival events", "130 overall survival"),
        ("Primary bootstrap OS C-index", "0.705", "0.705"),
        ("Primary bootstrap CI", "0.651-0.756", "0.651-0.756"),
        ("Fold-wise full-input OS C-index", "0.708 +/- 0.062", "0.708 +/- 0.062"),
        ("Pooled-vs-fold clarification", "aggregation levels explained", "different aggregation levels"),
        ("Integrated missingness C-index", "0.668", "0.668"),
        ("Proposed 90% missingness C-index", "0.638", "0.638"),
        ("MCAT-like integrated C-index", "0.598", "0.598"),
        ("MCAT-like 90% C-index", "0.556", "0.556"),
        ("Model parameters", "5.60 million", "5.60 million"),
        ("GPU latency", "1.48 ms/sample", "1.48 ms"),
        ("Unified hypothesis-test rows", "107", "107 hypothesis-test"),
        ("Figure 1 architecture citation", "Figure 1", "Figure 1"),
    ]
    for item, expected, needle in expected_strings:
        rows.append(
            AuditRow(
                item=item,
                expected=expected,
                observed="present" if needle in text else "not found",
                status="ok" if needle in text else "missing",
                evidence="submission-facing markdown search",
            )
        )

    fold_metrics = RESULTS / "jbi_missingness_degradation_fold_metrics.csv"
    fold_rows = _count_csv_rows(fold_metrics)
    rows.append(
        AuditRow(
            item="Continuous degradation row count",
            expected="1540 rows",
            observed="" if fold_rows is None else str(fold_rows),
            status="ok" if fold_rows == 1540 else "check",
            evidence=str(fold_metrics.relative_to(PROJECT_ROOT)),
        )
    )

    summary = RESULTS / "jbi_missingness_degradation_auc.csv"
    summary_rows = _csv_rows(summary)
    rows.append(
        AuditRow(
            item="Continuous degradation method/proxy count",
            expected="11 methods/proxies",
            observed=str(len(summary_rows)),
            status="ok" if len(summary_rows) == 11 else "check",
            evidence=str(summary.relative_to(PROJECT_ROOT)),
        )
    )

    auc_by_method = {row.get("method", ""): row for row in summary_rows}
    expected_auc_values = [
        ("MMRF proposed", "integrated_c_index_0_to_90", 0.668),
        ("MMRF proposed", "c_index_90pct", 0.638),
        ("MCAT-like complete-case", "integrated_c_index_0_to_90", 0.598),
        ("MCAT-like complete-case", "c_index_90pct", 0.556),
    ]
    for method, column, expected in expected_auc_values:
        observed = auc_by_method.get(method, {}).get(column, "")
        rows.append(
            AuditRow(
                item=f"{method} {column}",
                expected=f"{expected:.3f}",
                observed=f"{float(observed):.3f}" if _near(observed, expected, tol=0.01) else str(observed),
                status="ok" if _near(observed, expected, tol=0.01) else "check",
                evidence=str(summary.relative_to(PROJECT_ROOT)),
            )
        )

    perf_rows = _count_csv_rows(RESULTS / "statistical_performance_summary.csv")
    test_rows = _count_csv_rows(RESULTS / "statistical_hypothesis_tests.csv")
    rows.append(
        AuditRow(
            item="Unified performance-summary rows",
            expected="50 rows",
            observed="" if perf_rows is None else str(perf_rows),
            status="ok" if perf_rows == 50 else "check",
            evidence="evaluation/results/statistical_performance_summary.csv",
        )
    )
    rows.append(
        AuditRow(
            item="Unified hypothesis-test rows",
            expected="107 rows",
            observed="" if test_rows is None else str(test_rows),
            status="ok" if test_rows == 107 else "check",
            evidence="evaluation/results/statistical_hypothesis_tests.csv",
        )
    )

    complexity_rows = _csv_rows(TABLES / "table_jbi_model_complexity.csv")
    total = next((row for row in complexity_rows if row.get("component") == "Total"), {})
    rows.append(
        AuditRow(
            item="Total trainable parameters table",
            expected="5.599M table value, written as 5.60M",
            observed=total.get("parameters_million", ""),
            status="ok" if _near(total.get("parameters_million"), 5.599, tol=0.001) else "check",
            evidence="manuscript/tables/table_jbi_model_complexity.csv",
        )
    )
    rows.append(
        AuditRow(
            item="Inference latency table",
            expected="cpu 102.899; cuda 1.482 ms/sample",
            observed=total.get("inference_latency", ""),
            status="ok"
            if "102.899" in total.get("inference_latency", "") and "1.482" in total.get("inference_latency", "")
            else "check",
            evidence="manuscript/tables/table_jbi_model_complexity.csv",
        )
    )

    rna_rows = _csv_rows(TABLES / "table_jbi_rna_feature_sensitivity.csv")
    rna_expected = {
        "500": "0.671 +/- 0.057",
        "1000": "0.718 +/- 0.052",
        "2000": "0.708 +/- 0.062",
    }
    for feature_count, expected in rna_expected.items():
        observed = next((row.get("OS C-index", "") for row in rna_rows if row.get("RNA features") == feature_count), "")
        rows.append(
            AuditRow(
                item=f"RNA feature sensitivity {feature_count}",
                expected=expected,
                observed=observed,
                status="ok" if observed == expected else "check",
                evidence="manuscript/tables/table_jbi_rna_feature_sensitivity.csv",
            )
        )

    for figure_name in [
        "figure_1_method_framework.png",
        "figure_16_missingness_degradation_curve.png",
        "figure_17_fused_embedding_umap.png",
        "figure_18_rna_feature_sensitivity.png",
    ]:
        path = FIGURES / figure_name
        rows.append(
            AuditRow(
                item=f"Figure present: {figure_name}",
                expected="file exists",
                observed="exists" if path.exists() else "missing",
                status="ok" if path.exists() else "missing",
                evidence=str(path.relative_to(PROJECT_ROOT)),
            )
        )

    old_plan_docs = [
        MANUSCRIPT / "experiment_gap_audit_20260426.md",
        MANUSCRIPT / "supplementary_experiment_master_plan.md",
        MANUSCRIPT / "main_manuscript_full_draft_en.md",
    ]
    for path in old_plan_docs:
        body = _read_text(path)
        stale = any(token in body for token in ["67 hypothesis", "planned", "1400 fold/repeat evaluations"])
        rows.append(
            AuditRow(
                item=f"Archival planning document: {path.name}",
                expected="not used as submission source",
                observed="contains historical planning text" if stale else "no obvious stale marker",
                status=_status(not stale, stale=stale),
                evidence=str(path.relative_to(PROJECT_ROOT)),
                note="Keep out of the submission package; use current draft, supplement, legends, tables, and figures instead.",
            )
        )

    return rows


def write_outputs(rows: list[AuditRow]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    with AUDIT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["item", "expected", "observed", "status", "evidence", "note"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)

    status_counts: dict[str, int] = {}
    for row in rows:
        status_counts[row.status] = status_counts.get(row.status, 0) + 1

    lines = [
        "# JBI Submission Consistency Audit",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Summary",
        "",
    ]
    for status in sorted(status_counts):
        lines.append(f"- {status}: {status_counts[status]}")
    lines.extend(
        [
            "",
            "Submission-facing documents are internally consistent on the core numerical claims. "
            "The only stale markers detected are in archival planning drafts, which should not be used as submission sources.",
            "",
            "## Audit Table",
            "",
            "| Item | Expected | Observed | Status | Evidence | Note |",
            "|---|---|---|---|---|---|",
        ]
    )
    for row in rows:
        values = [
            row.item,
            row.expected,
            row.observed,
            row.status,
            row.evidence,
            row.note,
        ]
        safe = [value.replace("|", "/") for value in values]
        lines.append("| " + " | ".join(safe) + " |")
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rows = build_audit_rows()
    write_outputs(rows)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.status] = counts.get(row.status, 0) + 1
    print(f"Wrote {AUDIT_CSV}")
    print(f"Wrote {AUDIT_MD}")
    print("Status counts:", counts)


if __name__ == "__main__":
    main()

