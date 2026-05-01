"""Build unified manuscript statistical tables.

The project has accumulated several result files with different statistical
formats. This script harmonizes them into manuscript-ready summary tables:

1. performance estimates with confidence intervals,
2. hypothesis tests and paired deltas,
3. a reporting checklist for reviewer-facing completeness.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


RESULTS = Path("evaluation/results")
TABLES = Path("manuscript/tables")
TABLES.mkdir(parents=True, exist_ok=True)


def _fmt(value: float | int | str | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    if isinstance(value, str):
        return value
    return f"{float(value):.{digits}f}"


def _bh_fdr(p_values: list[float | None]) -> list[float | None]:
    values = np.asarray([np.nan if p is None else p for p in p_values], dtype=float)
    out = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        return [None for _ in p_values]
    p = values[valid]
    order = np.argsort(p)
    ranked = p[order]
    m = len(ranked)
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    tmp = np.empty_like(adjusted)
    tmp[order] = adjusted
    out[valid] = tmp
    return [None if not np.isfinite(value) else float(value) for value in out]


def _bootstrap_delta_auc(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    metric: str = "auroc",
    n_bootstrap: int = 2000,
) -> tuple[float, float, float, float]:
    if len(np.unique(y_true)) < 2:
        return np.nan, np.nan, np.nan, np.nan
    fn = roc_auc_score if metric == "auroc" else average_precision_score
    point = float(fn(y_true, score_a) - fn(y_true, score_b))
    rng = np.random.default_rng(42)
    deltas = []
    indices = np.arange(len(y_true))
    for _ in range(n_bootstrap):
        sample = rng.choice(indices, size=len(indices), replace=True)
        if len(np.unique(y_true[sample])) < 2:
            continue
        deltas.append(float(fn(y_true[sample], score_a[sample]) - fn(y_true[sample], score_b[sample])))
    if not deltas:
        return point, np.nan, np.nan, np.nan
    arr = np.asarray(deltas)
    p_two_sided = 2.0 * min(np.mean(arr <= 0), np.mean(arr >= 0))
    return point, float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)), float(min(p_two_sided, 1.0))


def _add_performance_rows(rows: list[dict]) -> None:
    summary = RESULTS / "summary_table.csv"
    if summary.exists():
        df = pd.read_csv(summary)
        for row in df.to_dict(orient="records"):
            rows.append({
                "section": "Main performance",
                "analysis": row["setting"],
                "cohort": row["cohort"],
                "endpoint": "OS",
                "metric": "C-index",
                "estimate": row.get("os_c_index"),
                "ci95": row.get("os_c_index_ci95"),
                "n": row.get("n_samples"),
                "events_or_positive": row.get("n_events"),
                "statistical_method": "Bootstrap 95% CI",
                "note": row.get("note", ""),
            })
            for horizon in ["auc_1yr", "auc_3yr", "auc_5yr"]:
                rows.append({
                    "section": "Main performance",
                    "analysis": row["setting"],
                    "cohort": row["cohort"],
                    "endpoint": "OS",
                    "metric": horizon.upper().replace("_", " "),
                    "estimate": row.get(horizon),
                    "ci95": row.get(f"{horizon}_ci95"),
                    "n": row.get("n_samples"),
                    "events_or_positive": row.get("n_events"),
                    "statistical_method": "Bootstrap 95% CI",
                    "note": row.get("note", ""),
                })

    endpoint = RESULTS / "cptac_endpoint_expansion_highlights.csv"
    if endpoint.exists():
        df = pd.read_csv(endpoint)
        for row in df.to_dict(orient="records"):
            estimate = str(row["auroc_fmt"]).split(" ")[0]
            ci = ""
            if "(" in str(row["auroc_fmt"]):
                ci = str(row["auroc_fmt"]).split("(", 1)[1].rstrip(")")
            rows.append({
                "section": "CPTAC exploratory endpoints",
                "analysis": f"{row['feature_source']} | {row['scenario']} | {row['score']}",
                "cohort": "CPTAC-COAD",
                "endpoint": row["endpoint"],
                "metric": "AUROC",
                "estimate": estimate,
                "ci95": ci,
                "n": row["n"],
                "events_or_positive": row["n_positive"],
                "statistical_method": "Bootstrap 95% CI",
                "note": "Exploratory endpoint; inference-only, no CPTAC fitting",
            })

    ctrans = RESULTS / "path_foundation_feature_comparison.csv"
    if ctrans.exists():
        df = pd.read_csv(ctrans)
        for row in df.to_dict(orient="records"):
            rows.append({
                "section": "Pathology foundation comparison",
                "analysis": f"{row['feature_source']} | {row['setting']}",
                "cohort": row["cohort"],
                "endpoint": "OS",
                "metric": "C-index",
                "estimate": row["c_index_mean"],
                "ci95": "",
                "n": "",
                "events_or_positive": "",
                "statistical_method": "Mean +/- SD across folds or external point estimate",
                "note": row.get("os_c_index", ""),
            })


def _add_hypothesis_rows(rows: list[dict]) -> None:
    ablation = RESULTS / "tcga_ablation_full_5fold_paired_stats.csv"
    if ablation.exists():
        df = pd.read_csv(ablation)
        for row in df.to_dict(orient="records"):
            if row["variant"] == "full_model":
                continue
            rows.append({
                "family": "TCGA ablation",
                "comparison": f"{row['variant']} vs full_model",
                "endpoint": "OS",
                "metric": "Delta C-index",
                "estimate": row["mean_delta_c_index_vs_full"],
                "ci95": "",
                "test": "Paired t-test across five folds; Wilcoxon sensitivity",
                "p_value": row["paired_t_p"],
                "fdr_bh": row["paired_t_fdr_bh"],
                "n_pairs": row["n_folds"],
                "interpretation": "No corrected significant difference" if row["paired_t_fdr_bh"] >= 0.05 else "Corrected significant difference",
            })

    clinical = RESULTS / "tcga_clinical_incremental_paired_stats.csv"
    if clinical.exists():
        df = pd.read_csv(clinical)
        pvals = df["paired_t_p"].tolist()
        fdrs = _bh_fdr(pvals)
        for row, fdr in zip(df.to_dict(orient="records"), fdrs):
            rows.append({
                "family": "Clinical incremental value",
                "comparison": row["comparison"],
                "endpoint": "OS",
                "metric": "Delta C-index",
                "estimate": row["mean_delta_c_index"],
                "ci95": "",
                "test": "Paired t-test across five folds; Wilcoxon sensitivity",
                "p_value": row["paired_t_p"],
                "fdr_bh": fdr,
                "n_pairs": row["n_folds"],
                "interpretation": "Supports incremental value" if row["paired_t_p"] < 0.05 else "Not significant",
            })

    matched = RESULTS / "cptac_matched_monotonicity_deltas.csv"
    if matched.exists():
        df = pd.read_csv(matched)
        for row in df.to_dict(orient="records"):
            rows.append({
                "family": "CPTAC matched modality addition",
                "comparison": f"{row['Added']} vs {row['Base']}",
                "endpoint": "OS",
                "metric": "Delta C-index",
                "estimate": row["Delta_C_index"],
                "ci95": f"{row['Delta_C_index_ci_low']:.3f}-{row['Delta_C_index_ci_high']:.3f}",
                "test": "Matched-patient bootstrap CI",
                "p_value": "",
                "fdr_bh": "",
                "n_pairs": "",
                "interpretation": "Monotonic increase" if int(row["Monotonic_non_decreasing"]) else "No monotonic increase",
            })


def _add_missing_training_tests(rows: list[dict]) -> None:
    path = RESULTS / "missing_training_protocol_fold_metrics.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    reference = "curriculum_existing"
    scenarios = ["full", "no_path", "no_rna", "path_only", "random_30", "random_50", "random_70"]
    comparisons: list[dict] = []
    for scenario in scenarios:
        ref = df[(df["variant"] == reference) & (df["scenario"] == scenario)].sort_values("fold")
        if len(ref) != 5:
            continue
        for variant in sorted(set(df["variant"]) - {reference}):
            cur = df[(df["variant"] == variant) & (df["scenario"] == scenario)].sort_values("fold")
            merged = ref[["fold", "c_index"]].merge(cur[["fold", "c_index"]], on="fold", suffixes=("_ref", "_variant"))
            if len(merged) != 5:
                continue
            delta = merged["c_index_variant"].to_numpy() - merged["c_index_ref"].to_numpy()
            p_t = float(ttest_rel(merged["c_index_variant"], merged["c_index_ref"]).pvalue)
            try:
                p_w = float(wilcoxon(delta).pvalue)
            except ValueError:
                p_w = np.nan
            comparisons.append({
                "family": "Training-time missingness protocol",
                "comparison": f"{variant} vs {reference} | {scenario}",
                "endpoint": "OS",
                "metric": "Delta C-index",
                "estimate": float(np.mean(delta)),
                "ci95": "",
                "test": "Paired t-test across five folds; Wilcoxon sensitivity",
                "p_value": p_t,
                "wilcoxon_p": p_w,
                "n_pairs": 5,
                "interpretation": "Exploratory protocol comparison",
            })
    fdrs = _bh_fdr([row["p_value"] for row in comparisons])
    for row, fdr in zip(comparisons, fdrs):
        row["fdr_bh"] = fdr
        rows.append(row)


def _add_jbi_missingness_degradation_tests(rows: list[dict]) -> None:
    path = RESULTS / "jbi_missingness_paired_stats.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    for row in df.to_dict(orient="records"):
        rows.append({
            "family": "JBI continuous missingness degradation",
            "comparison": row["comparison"],
            "endpoint": "OS",
            "metric": row["metric"],
            "estimate": row["mean_delta_reference_minus_baseline"],
            "ci95": "",
            "test": "Paired t-test across five folds; Wilcoxon sensitivity; BH-FDR within metric family",
            "p_value": row["paired_t_p"],
            "fdr_bh": row["paired_t_fdr_bh"],
            "n_pairs": row["n_folds"],
            "interpretation": row["interpretation"],
        })


def _add_cptac_endpoint_delta_tests(rows: list[dict]) -> None:
    orig_pred_path = RESULTS / "cptac_endpoint_expansion_predictions.csv"
    ct_pred_path = RESULTS / "cptac_ctranspath_endpoint_expansion_predictions.csv"
    endpoint_path = RESULTS / "cptac_endpoint_expansion_patient_table.csv"
    if not (orig_pred_path.exists() and ct_pred_path.exists() and endpoint_path.exists()):
        return
    orig = pd.read_csv(orig_pred_path)
    ct = pd.read_csv(ct_pred_path)
    endpoints = pd.read_csv(endpoint_path)
    endpoint_names = ["tumor_present_event", "new_tumor_event_binary", "disease_activity_event", "kras", "braf", "nras"]
    comparisons: list[dict] = []
    for scenario in sorted(set(orig["scenario"]) & set(ct["scenario"])):
        o = orig[orig["scenario"] == scenario]
        c = ct[ct["scenario"] == scenario]
        merged = o.merge(c, on="sample_id", suffixes=("_original", "_ctranspath")).merge(endpoints, on="sample_id", how="left")
        for endpoint in endpoint_names:
            score_base = "risk_score" if endpoint not in {"kras", "braf", "nras"} else f"{endpoint}_prob"
            original_col = f"{score_base}_original"
            ctrans_col = f"{score_base}_ctranspath"
            if original_col not in merged or ctrans_col not in merged or endpoint not in merged:
                continue
            y = pd.to_numeric(merged[endpoint], errors="coerce")
            valid = y.notna() & ~y.isin([-1, -999])
            y_true = y[valid].astype(int).to_numpy()
            score_ct = pd.to_numeric(merged.loc[valid, ctrans_col], errors="coerce").to_numpy(dtype=float)
            score_orig = pd.to_numeric(merged.loc[valid, original_col], errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(score_ct) & np.isfinite(score_orig)
            y_true = y_true[finite]
            score_ct = score_ct[finite]
            score_orig = score_orig[finite]
            if len(y_true) < 10 or len(np.unique(y_true)) < 2:
                continue
            delta, low, high, p = _bootstrap_delta_auc(y_true, score_ct, score_orig, "auroc")
            comparisons.append({
                "family": "CPTAC CTransPath vs original endpoint transfer",
                "comparison": f"CTransPath vs original | {scenario} | {endpoint}",
                "endpoint": endpoint,
                "metric": "Delta AUROC",
                "estimate": delta,
                "ci95": f"{low:.3f}-{high:.3f}" if np.isfinite(low) else "",
                "test": "Paired bootstrap delta AUROC",
                "p_value": p,
                "n_pairs": len(y_true),
                "interpretation": "Exploratory paired external comparison",
            })
    fdrs = _bh_fdr([row["p_value"] for row in comparisons])
    for row, fdr in zip(comparisons, fdrs):
        row["fdr_bh"] = fdr
        rows.append(row)


def _build_checklist(summary: pd.DataFrame, tests: pd.DataFrame) -> pd.DataFrame:
    items = [
        ("Primary TCGA OS C-index has bootstrap CI", (summary["section"] == "Main performance").any()),
        ("CPTAC OS external inference has bootstrap CI", summary["cohort"].astype(str).str.contains("CPTAC").any()),
        ("SurGen external WSI-only result is included", summary["cohort"].astype(str).str.contains("SurGen").any()),
        ("Complete ablation paired tests are included", tests["family"].astype(str).str.contains("TCGA ablation").any()),
        ("Clinical incremental paired tests are included", tests["family"].astype(str).str.contains("Clinical incremental").any()),
        ("Training-time missingness paired tests are included", tests["family"].astype(str).str.contains("Training-time").any()),
        ("Continuous missingness paired tests are included", tests["family"].astype(str).str.contains("JBI continuous missingness").any()),
        ("CPTAC matched modality bootstrap deltas are included", tests["family"].astype(str).str.contains("matched modality").any()),
        ("CPTAC exploratory endpoint bootstrap CIs are included", summary["section"].astype(str).str.contains("CPTAC exploratory").any()),
        ("CPTAC CTransPath-vs-original paired endpoint deltas are included", tests["family"].astype(str).str.contains("CTransPath vs original").any()),
        ("FDR/BH column is present for multiple-comparison families", "fdr_bh" in tests.columns),
    ]
    return pd.DataFrame([
        {"item": item, "status": "complete" if ok else "missing"}
        for item, ok in items
    ])


def main() -> None:
    performance_rows: list[dict] = []
    hypothesis_rows: list[dict] = []

    _add_performance_rows(performance_rows)
    _add_hypothesis_rows(hypothesis_rows)
    _add_missing_training_tests(hypothesis_rows)
    _add_jbi_missingness_degradation_tests(hypothesis_rows)
    _add_cptac_endpoint_delta_tests(hypothesis_rows)

    performance = pd.DataFrame(performance_rows)
    tests = pd.DataFrame(hypothesis_rows)
    if "p_value" in tests.columns:
        tests["p_value"] = pd.to_numeric(tests["p_value"], errors="coerce")
    if "fdr_bh" in tests.columns:
        tests["fdr_bh"] = pd.to_numeric(tests["fdr_bh"], errors="coerce")

    checklist = _build_checklist(performance, tests)

    performance.to_csv(RESULTS / "statistical_performance_summary.csv", index=False)
    tests.to_csv(RESULTS / "statistical_hypothesis_tests.csv", index=False)
    checklist.to_csv(RESULTS / "statistical_reporting_checklist.csv", index=False)

    performance.to_csv(TABLES / "table_statistical_performance_summary.csv", index=False)
    tests.to_csv(TABLES / "table_statistical_hypothesis_tests.csv", index=False)
    checklist.to_csv(TABLES / "table_statistical_reporting_checklist.csv", index=False)

    print("Performance summary rows:", len(performance))
    print("Hypothesis test rows:", len(tests))
    print("Checklist:")
    print(checklist.to_string(index=False))
    print("\nTop hypothesis-test rows by nominal p-value:")
    if not tests.empty and "p_value" in tests:
        print(tests.sort_values("p_value", na_position="last").head(15).to_string(index=False))


if __name__ == "__main__":
    main()

