"""Generate TCGA survival figures, statistics, and Cox baselines.

Outputs:
    evaluation/results/tcga_cv_predictions.csv
    evaluation/results/tcga_survival_metrics.csv
    evaluation/results/tcga_ablation_paired_stats.csv
    evaluation/results/tcga_cox_baselines.csv
    evaluation/results/tcga_calibration.csv
    manuscript/figures/figure_2_tcga_km.png
    manuscript/figures/figure_tcga_calibration.png
    manuscript/tables/table_tcga_survival_metrics.csv
    manuscript/tables/table_tcga_ablation_paired_stats.csv
    manuscript/tables/table_tcga_cox_baselines.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.tcga_dataset import TCGADataset
from evaluation.evaluate import _run_inference
from evaluation.metrics import calibration_curve, concordance_index, log_rank_test, time_dependent_auc
from models.mmrf import MMRF
from scripts.train import _eligible_training_ids


def _risk_from_hazard(hazard: torch.Tensor) -> np.ndarray:
    return torch.sigmoid(hazard).sum(dim=1).detach().cpu().numpy()


def _load_fold_model(config, fold: int, checkpoint_root: Path) -> MMRF:
    checkpoint = torch.load(checkpoint_root / f"fold_{fold}" / "best_model.pt", map_location="cpu", weights_only=False)
    model = MMRF(config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def _save_km_plot(predictions: pd.DataFrame, output_path: Path) -> float:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    median_risk = predictions["risk"].median()
    low = predictions["risk"] <= median_risk
    high = ~low

    result = logrank_test(
        predictions.loc[low, "os_time"],
        predictions.loc[high, "os_time"],
        event_observed_A=predictions.loc[low, "os_event"],
        event_observed_B=predictions.loc[high, "os_event"],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=180)
    for mask, label, color in [
        (low, "Low predicted risk", "#2f6f73"),
        (high, "High predicted risk", "#b04a3f"),
    ]:
        kmf = KaplanMeierFitter()
        kmf.fit(
            predictions.loc[mask, "os_time"],
            event_observed=predictions.loc[mask, "os_event"],
            label=label,
        )
        kmf.plot_survival_function(ax=ax, ci_show=True, color=color)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Overall survival probability")
    ax.set_title(f"TCGA 5-fold CV risk stratification\nlog-rank p={result.p_value:.3g}")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return float(result.p_value)


def _save_calibration(predictions: pd.DataFrame, eval_times: list[float], results_dir: Path, figures_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The model emits relative hazards, not directly calibrated survival probabilities.
    # This proxy calibration is used as a sanity check and should be reported as such.
    risk = predictions["risk"].to_numpy(dtype=float)
    scaled_risk = (risk - np.nanmin(risk)) / max(np.nanmax(risk) - np.nanmin(risk), 1e-8)
    predicted_survival_proxy = 1.0 - scaled_risk

    rows = []
    fig, axes = plt.subplots(1, len(eval_times), figsize=(4.2 * len(eval_times), 3.8), dpi=180)
    if len(eval_times) == 1:
        axes = [axes]
    for ax, time_years in zip(axes, eval_times):
        predicted, observed = calibration_curve(
            predicted_survival_proxy,
            predictions["os_time"].to_numpy(dtype=float),
            predictions["os_event"].to_numpy(dtype=int),
            float(time_years),
        )
        for bin_idx, (pred, obs) in enumerate(zip(predicted, observed)):
            rows.append({
                "time_years": float(time_years),
                "bin": bin_idx,
                "predicted_survival_proxy": float(pred),
                "km_observed_survival": float(obs),
            })
        ax.plot([0, 1], [0, 1], linestyle="--", color="#8a8a8a", linewidth=1)
        ax.scatter(predicted, observed, color="#2f6f73", s=32)
        ax.set_title(f"{time_years:g}-year")
        ax.set_xlabel("Predicted survival proxy")
        ax.set_ylabel("KM observed survival")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(figures_dir / "figure_tcga_calibration.png")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(results_dir / "tcga_calibration.csv", index=False)


def _tcga_predictions(config, checkpoint_root: Path, results_dir: Path, figures_dir: Path) -> pd.DataFrame:
    processed_root = Path(config.data.processed_dir)
    full_dataset = TCGADataset(processed_root / "tcga")
    eligible_ids = _eligible_training_ids(full_dataset, "tcga")
    split_path = processed_root / "tcga" / "cv_splits.json"
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    device = torch.device("cuda" if str(config.device).startswith("cuda") and torch.cuda.is_available() else "cpu")

    rows = []
    for fold in range(int(config.data.cv_folds)):
        val_ids = [sample_id for sample_id in splits[f"fold_{fold}"]["val"] if sample_id in eligible_ids]
        dataset = TCGADataset(processed_root / "tcga", sample_ids=val_ids)
        model = _load_fold_model(config, fold, checkpoint_root).to(device)
        outputs = _run_inference(model, dataset, {"name": "full", "mask": [1, 1, 0, 1]}, device)
        risk = _risk_from_hazard(outputs["hazard"])
        for idx, sample_id in enumerate(dataset.sample_ids):
            rows.append({
                "sample_id": sample_id,
                "fold": fold,
                "risk": float(risk[idx]),
                "os_time": float(outputs["os_time"][idx]),
                "os_event": int(outputs["os_event"][idx]),
            })

    predictions = pd.DataFrame(rows)
    predictions.to_csv(results_dir / "tcga_cv_predictions.csv", index=False)

    hazard = torch.tensor(predictions["risk"].to_numpy(dtype="float32"))
    times = torch.tensor(predictions["os_time"].to_numpy(dtype="float32"))
    events = torch.tensor(predictions["os_event"].to_numpy(dtype="float32"))
    aucs = time_dependent_auc(hazard, times, events, [float(t) for t in config.evaluation.eval_time_points])
    km_p = _save_km_plot(predictions, figures_dir / "figure_2_tcga_km.png")
    metrics = {
        "c_index": concordance_index(hazard, times, events),
        "auc_1yr": aucs.get(1.0, float("nan")),
        "auc_3yr": aucs.get(3.0, float("nan")),
        "auc_5yr": aucs.get(5.0, float("nan")),
        "logrank_p": km_p,
    }
    pd.DataFrame([metrics]).to_csv(results_dir / "tcga_survival_metrics.csv", index=False)
    _save_calibration(predictions, [float(t) for t in config.evaluation.eval_time_points], results_dir, figures_dir)
    return predictions


def _paired_ablation_stats(results_dir: Path) -> None:
    ablation_path = results_dir / "tcga_ablation.csv"
    if not ablation_path.exists():
        return
    df = pd.read_csv(ablation_path)
    full = df[df["variant"] == "full_model"].sort_values("fold")
    rows = []
    for variant, group in df.groupby("variant"):
        if variant == "full_model":
            continue
        group = group.sort_values("fold")
        merged = full[["fold", "c_index"]].merge(group[["fold", "c_index"]], on="fold", suffixes=("_full", "_variant"))
        if merged.empty:
            continue
        diff = merged["c_index_variant"] - merged["c_index_full"]
        try:
            from scipy.stats import ttest_rel, wilcoxon

            p_t = float(ttest_rel(merged["c_index_variant"], merged["c_index_full"], nan_policy="omit").pvalue)
            p_w = float(wilcoxon(merged["c_index_variant"], merged["c_index_full"]).pvalue)
        except Exception:
            p_t = float("nan")
            p_w = float("nan")
        rows.append({
            "variant": variant,
            "n_folds": int(len(merged)),
            "mean_delta_c_index": float(diff.mean()),
            "std_delta_c_index": float(diff.std(ddof=1)),
            "paired_t_p": p_t,
            "wilcoxon_p": p_w,
        })
    pd.DataFrame(rows).to_csv(results_dir / "tcga_ablation_paired_stats.csv", index=False)


def _feature_matrix(dataset: TCGADataset, sample_ids: list[str], modality: str) -> tuple[np.ndarray, list[str]]:
    vectors = []
    kept_ids = []
    for sample_id in sample_ids:
        if modality == "clin" and sample_id in dataset.clin_features:
            vectors.append(dataset.clin_features[sample_id].numpy())
            kept_ids.append(sample_id)
        elif modality == "rna" and sample_id in dataset.rna_features:
            vectors.append(dataset.rna_features[sample_id].numpy())
            kept_ids.append(sample_id)
        elif modality == "path":
            path = dataset._find_path_feature(sample_id)
            if path is None:
                continue
            payload = torch.load(path, map_location="cpu")
            features = payload.get("features", payload) if isinstance(payload, dict) else payload
            vectors.append(torch.as_tensor(features, dtype=torch.float32).mean(dim=0).numpy())
            kept_ids.append(sample_id)
    if not vectors:
        return np.empty((0, 0), dtype=np.float32), []
    return np.vstack(vectors).astype(np.float32), kept_ids


def _labels_for_ids(dataset: TCGADataset, sample_ids: list[str]) -> pd.DataFrame:
    rows = []
    for sample_id in sample_ids:
        label = dataset.labels[sample_id]
        rows.append({
            "sample_id": sample_id,
            "os_time": max(float(label["os_time"]), 1.0),
            "os_event": int(label["os_event"]),
        })
    return pd.DataFrame(rows)


def _select_by_train_variance(train_x: np.ndarray, val_x: np.ndarray, max_features: int) -> tuple[np.ndarray, np.ndarray]:
    if train_x.shape[1] <= max_features:
        return train_x, val_x
    variances = np.nanvar(train_x, axis=0)
    selected = np.argsort(variances)[-max_features:]
    return train_x[:, selected], val_x[:, selected]


def _cox_baselines(config, results_dir: Path) -> None:
    try:
        from lifelines import CoxPHFitter
        from lifelines.utils import concordance_index as lifelines_c_index
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
    except Exception:
        return

    processed_root = Path(config.data.processed_dir)
    dataset = TCGADataset(processed_root / "tcga")
    eligible_ids = _eligible_training_ids(dataset, "tcga")
    splits = json.loads((processed_root / "tcga" / "cv_splits.json").read_text(encoding="utf-8"))
    baseline_specs = {
        "Clinical Cox": ["clin"],
        "RNA Cox": ["rna"],
        "Path Cox": ["path"],
        "RNA + Clinical Cox": ["rna", "clin"],
        "Path + RNA + Clinical Cox": ["path", "rna", "clin"],
    }
    max_dims = {"rna": 200, "path": 128, "clin": 10}
    rows = []

    for fold in range(int(config.data.cv_folds)):
        train_ids = [sample_id for sample_id in splits[f"fold_{fold}"]["train"] if sample_id in eligible_ids]
        val_ids = [sample_id for sample_id in splits[f"fold_{fold}"]["val"] if sample_id in eligible_ids]
        for name, modalities in baseline_specs.items():
            train_parts = []
            val_parts = []
            train_kept = None
            val_kept = None
            for modality in modalities:
                train_x, train_mod_ids = _feature_matrix(dataset, train_ids, modality)
                val_x, val_mod_ids = _feature_matrix(dataset, val_ids, modality)
                if train_kept is None:
                    train_kept = train_mod_ids
                    val_kept = val_mod_ids
                else:
                    train_kept = [sid for sid in train_kept if sid in set(train_mod_ids)]
                    val_kept = [sid for sid in val_kept if sid in set(val_mod_ids)]
            if not train_kept or not val_kept:
                continue

            for modality in modalities:
                train_x, train_mod_ids = _feature_matrix(dataset, train_kept, modality)
                val_x, val_mod_ids = _feature_matrix(dataset, val_kept, modality)
                train_x, val_x = _select_by_train_variance(train_x, val_x, max_dims[modality])
                train_parts.append(train_x)
                val_parts.append(val_x)

            train_x = np.concatenate(train_parts, axis=1)
            val_x = np.concatenate(val_parts, axis=1)
            imputer = SimpleImputer(strategy="median")
            train_x = imputer.fit_transform(train_x)
            val_x = imputer.transform(val_x)
            feature_variance = np.nanvar(train_x, axis=0)
            keep_features = feature_variance > 1e-8
            if not np.any(keep_features):
                rows.append({"method": name, "fold": fold, "c_index": float("nan"), "n_train": len(train_kept), "n_val": len(val_kept)})
                continue
            train_x = train_x[:, keep_features]
            val_x = val_x[:, keep_features]
            scaler = StandardScaler()
            train_x = scaler.fit_transform(train_x)
            val_x = scaler.transform(val_x)

            train_y = _labels_for_ids(dataset, train_kept)
            val_y = _labels_for_ids(dataset, val_kept)
            train_df = pd.DataFrame(train_x, columns=[f"x{i}" for i in range(train_x.shape[1])])
            train_df["os_time"] = train_y["os_time"].to_numpy()
            train_df["os_event"] = train_y["os_event"].to_numpy()
            try:
                cph = CoxPHFitter(penalizer=1.0)
                cph.fit(train_df, duration_col="os_time", event_col="os_event", show_progress=False)
                val_df = pd.DataFrame(val_x, columns=[f"x{i}" for i in range(val_x.shape[1])])
                risk = cph.predict_partial_hazard(val_df).to_numpy().reshape(-1)
                c_index = float(lifelines_c_index(val_y["os_time"], -risk, val_y["os_event"]))
            except Exception:
                c_index = float("nan")
            rows.append({"method": name, "fold": fold, "c_index": c_index, "n_train": len(train_kept), "n_val": len(val_kept)})

    result = pd.DataFrame(rows)
    result.to_csv(results_dir / "tcga_cox_baselines.csv", index=False)
    if not result.empty:
        summary = result.groupby("method").agg(
            c_index_mean=("c_index", "mean"),
            c_index_std=("c_index", "std"),
            n_folds=("c_index", "count"),
        ).reset_index()
        summary.to_csv(results_dir / "tcga_cox_baselines_summary.csv", index=False)


def main() -> None:
    config = OmegaConf.load("configs/default.yaml")
    results_dir = Path("evaluation/results")
    figures_dir = Path("manuscript/figures")
    tables_dir = Path("manuscript/tables")
    results_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    _tcga_predictions(config, Path(config.output_dir), results_dir, figures_dir)
    _paired_ablation_stats(results_dir)
    _cox_baselines(config, results_dir)

    for filename in [
        "tcga_survival_metrics.csv",
        "tcga_ablation_paired_stats.csv",
        "tcga_cox_baselines_summary.csv",
    ]:
        source = results_dir / filename
        if source.exists():
            target_name = {
                "tcga_survival_metrics.csv": "table_tcga_survival_metrics.csv",
                "tcga_ablation_paired_stats.csv": "table_tcga_ablation_paired_stats.csv",
                "tcga_cox_baselines_summary.csv": "table_tcga_cox_baselines.csv",
            }[filename]
            pd.read_csv(source).to_csv(tables_dir / target_name, index=False)


if __name__ == "__main__":
    main()

