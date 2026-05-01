"""Run extended TCGA survival baselines on the fixed 5-fold splits.

The goal is to provide reviewer-facing classical and semi-classical survival
comparators for the primary OS endpoint without changing the main model code.

Outputs:
    evaluation/results/tcga_survival_baselines_extended.csv
    evaluation/results/tcga_survival_baselines_extended_summary.csv
    manuscript/tables/table_tcga_survival_baselines_extended.csv
"""
from __future__ import annotations

import argparse
import json
import math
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
from scripts.train import _eligible_training_ids


def _load_feature_matrix(dataset: TCGADataset, sample_ids: list[str], modality: str) -> tuple[np.ndarray, list[str]]:
    vectors: list[np.ndarray] = []
    kept_ids: list[str] = []
    for sample_id in sample_ids:
        if modality == "clin" and sample_id in dataset.clin_features:
            vectors.append(dataset.clin_features[sample_id].detach().cpu().numpy().reshape(-1))
            kept_ids.append(sample_id)
        elif modality == "rna" and sample_id in dataset.rna_features:
            vectors.append(dataset.rna_features[sample_id].detach().cpu().numpy().reshape(-1))
            kept_ids.append(sample_id)
        elif modality == "path":
            path = dataset._find_path_feature(sample_id)
            if path is None:
                continue
            payload = torch.load(path, map_location="cpu", weights_only=False)
            features = payload.get("features", payload) if isinstance(payload, dict) else payload
            tensor = torch.as_tensor(features, dtype=torch.float32)
            if tensor.ndim != 2 or tensor.shape[0] == 0:
                continue
            vectors.append(tensor.mean(dim=0).numpy())
            kept_ids.append(sample_id)
    if not vectors:
        return np.empty((0, 0), dtype=np.float32), []
    return np.vstack(vectors).astype(np.float32), kept_ids


def _labels(dataset: TCGADataset, sample_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    times = []
    events = []
    for sample_id in sample_ids:
        label = dataset.labels[sample_id]
        times.append(max(float(label["os_time"]), 1.0))
        events.append(bool(int(label["os_event"])))
    return np.asarray(times, dtype=np.float64), np.asarray(events, dtype=bool)


def _intersect_ordered(base_ids: list[str], *id_lists: list[str]) -> list[str]:
    common = set(base_ids)
    for ids in id_lists:
        common &= set(ids)
    return [sample_id for sample_id in base_ids if sample_id in common]


def _build_design(
    dataset: TCGADataset,
    train_ids: list[str],
    val_ids: list[str],
    modalities: list[str],
    max_rna_features: int,
    max_path_features: int,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    train_mod_ids: dict[str, list[str]] = {}
    val_mod_ids: dict[str, list[str]] = {}
    train_raw: dict[str, np.ndarray] = {}
    val_raw: dict[str, np.ndarray] = {}
    for modality in modalities:
        train_x, train_kept = _load_feature_matrix(dataset, train_ids, modality)
        val_x, val_kept = _load_feature_matrix(dataset, val_ids, modality)
        train_raw[modality] = train_x
        val_raw[modality] = val_x
        train_mod_ids[modality] = train_kept
        val_mod_ids[modality] = val_kept

    train_kept = _intersect_ordered(train_ids, *[train_mod_ids[m] for m in modalities])
    val_kept = _intersect_ordered(val_ids, *[val_mod_ids[m] for m in modalities])
    if not train_kept or not val_kept:
        return np.empty((0, 0)), np.empty((0, 0)), train_kept, val_kept

    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for modality in modalities:
        train_lookup = {sample_id: idx for idx, sample_id in enumerate(train_mod_ids[modality])}
        val_lookup = {sample_id: idx for idx, sample_id in enumerate(val_mod_ids[modality])}
        tx = np.vstack([train_raw[modality][train_lookup[sid]] for sid in train_kept])
        vx = np.vstack([val_raw[modality][val_lookup[sid]] for sid in val_kept])
        if modality in {"rna", "path"}:
            max_features = max_rna_features if modality == "rna" else max_path_features
            if tx.shape[1] > max_features:
                variances = np.nanvar(tx, axis=0)
                selected = np.argsort(variances)[-max_features:]
                tx = tx[:, selected]
                vx = vx[:, selected]
        train_parts.append(tx)
        val_parts.append(vx)

    return np.concatenate(train_parts, axis=1), np.concatenate(val_parts, axis=1), train_kept, val_kept


def _preprocess(train_x: np.ndarray, val_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    imputer = SimpleImputer(strategy="median")
    train_x = imputer.fit_transform(train_x)
    val_x = imputer.transform(val_x)

    keep = np.nanvar(train_x, axis=0) > 1e-8
    train_x = train_x[:, keep]
    val_x = val_x[:, keep]

    scaler = StandardScaler()
    return scaler.fit_transform(train_x).astype(np.float32), scaler.transform(val_x).astype(np.float32)


def _c_index(events: np.ndarray, times: np.ndarray, risk: np.ndarray) -> float:
    from sksurv.metrics import concordance_index_censored

    risk = np.asarray(risk, dtype=float).reshape(-1)
    if len(np.unique(risk)) < 2 or int(events.sum()) == 0:
        return float("nan")
    return float(concordance_index_censored(events.astype(bool), times.astype(float), risk)[0])


def _surv_y(events: np.ndarray, times: np.ndarray):
    from sksurv.util import Surv

    return Surv.from_arrays(event=events.astype(bool), time=times.astype(float))


def _fit_coxnet(train_x: np.ndarray, train_t: np.ndarray, train_e: np.ndarray, val_x: np.ndarray) -> tuple[np.ndarray, dict]:
    from sksurv.linear_model import CoxnetSurvivalAnalysis

    y = _surv_y(train_e, train_t)
    model = CoxnetSurvivalAnalysis(
        l1_ratio=0.5,
        alpha_min_ratio=0.01,
        n_alphas=50,
        max_iter=100000,
        fit_baseline_model=False,
    )
    model.fit(train_x, y)
    best_alpha = float(model.alphas_[0])
    best_c = -math.inf
    for alpha in model.alphas_:
        try:
            risk = model.predict(train_x, alpha=float(alpha))
            c = _c_index(train_e, train_t, risk)
        except Exception:
            continue
        if not math.isnan(c) and c > best_c:
            best_c = c
            best_alpha = float(alpha)
    return model.predict(val_x, alpha=best_alpha), {"alpha": best_alpha, "train_c": best_c}


def _fit_rsf(
    train_x: np.ndarray,
    train_t: np.ndarray,
    train_e: np.ndarray,
    val_x: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict]:
    from sksurv.ensemble import RandomSurvivalForest

    model = RandomSurvivalForest(
        n_estimators=300,
        min_samples_split=10,
        min_samples_leaf=10,
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    )
    model.fit(train_x, _surv_y(train_e, train_t))
    return model.predict(val_x), {"n_estimators": 300}


def _fit_gbs(
    train_x: np.ndarray,
    train_t: np.ndarray,
    train_e: np.ndarray,
    val_x: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict]:
    from sksurv.ensemble import GradientBoostingSurvivalAnalysis

    model = GradientBoostingSurvivalAnalysis(
        n_estimators=200,
        learning_rate=0.03,
        max_depth=2,
        random_state=seed,
    )
    model.fit(train_x, _surv_y(train_e, train_t))
    return model.predict(val_x), {"n_estimators": 200, "learning_rate": 0.03}


class _DeepSurv(torch.nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        hidden = min(256, max(32, input_dim // 2))
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.25),
            torch.nn.Linear(hidden, max(16, hidden // 2)),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.25),
            torch.nn.Linear(max(16, hidden // 2), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).reshape(-1)


def _cox_ph_loss(risk: torch.Tensor, times: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(times, descending=True)
    risk = risk[order]
    events = events[order]
    log_cumsum = torch.logcumsumexp(risk, dim=0)
    observed = events > 0
    if not bool(observed.any()):
        return risk.sum() * 0.0
    return -torch.mean(risk[observed] - log_cumsum[observed])


def _fit_deepsurv(
    train_x: np.ndarray,
    train_t: np.ndarray,
    train_e: np.ndarray,
    val_x: np.ndarray,
    val_t: np.ndarray,
    val_e: np.ndarray,
    seed: int,
    device: str,
) -> tuple[np.ndarray, dict]:
    torch.manual_seed(seed)
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)
    model = _DeepSurv(train_x.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_tensor = torch.tensor(train_x, dtype=torch.float32, device=dev)
    train_times = torch.tensor(train_t, dtype=torch.float32, device=dev)
    train_events = torch.tensor(train_e.astype(np.float32), dtype=torch.float32, device=dev)
    val_tensor = torch.tensor(val_x, dtype=torch.float32, device=dev)

    best_state = None
    best_c = -math.inf
    patience = 35
    stale = 0
    for _epoch in range(300):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = _cox_ph_loss(model(train_tensor), train_times, train_events)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            risk = model(val_tensor).detach().cpu().numpy()
        c = _c_index(val_e, val_t, risk)
        if not math.isnan(c) and c > best_c:
            best_c = c
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        risk = model(val_tensor).detach().cpu().numpy()
    return risk, {"best_val_c": best_c}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-rna-features", type=int, default=500)
    parser.add_argument("--max-path-features", type=int, default=256)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    processed_root = Path(config.data.processed_dir)
    dataset = TCGADataset(processed_root / "tcga")
    eligible_ids = _eligible_training_ids(dataset, "tcga")
    splits = json.loads((processed_root / "tcga" / "cv_splits.json").read_text(encoding="utf-8"))

    modality_sets = {
        "clinical": ["clin"],
        "rna_clinical": ["rna", "clin"],
        "path_clinical": ["path", "clin"],
        "path_rna_clinical": ["path", "rna", "clin"],
    }
    methods = ["elastic_net_cox", "random_survival_forest", "gradient_boosting_survival", "deepsurv_mlp"]
    rows: list[dict] = []

    for fold in range(int(config.data.cv_folds)):
        train_ids = [sample_id for sample_id in splits[f"fold_{fold}"]["train"] if sample_id in eligible_ids]
        val_ids = [sample_id for sample_id in splits[f"fold_{fold}"]["val"] if sample_id in eligible_ids]
        for feature_set, modalities in modality_sets.items():
            train_x, val_x, train_kept, val_kept = _build_design(
                dataset,
                train_ids,
                val_ids,
                modalities,
                max_rna_features=int(args.max_rna_features),
                max_path_features=int(args.max_path_features),
            )
            if train_x.size == 0 or val_x.size == 0:
                continue
            train_x, val_x = _preprocess(train_x, val_x)
            train_t, train_e = _labels(dataset, train_kept)
            val_t, val_e = _labels(dataset, val_kept)

            for method in methods:
                seed = int(config.seed) + fold
                try:
                    if method == "elastic_net_cox":
                        risk, details = _fit_coxnet(train_x, train_t, train_e, val_x)
                    elif method == "random_survival_forest":
                        risk, details = _fit_rsf(train_x, train_t, train_e, val_x, seed)
                    elif method == "gradient_boosting_survival":
                        risk, details = _fit_gbs(train_x, train_t, train_e, val_x, seed)
                    elif method == "deepsurv_mlp":
                        risk, details = _fit_deepsurv(train_x, train_t, train_e, val_x, val_t, val_e, seed, args.device)
                    else:
                        raise ValueError(method)
                    c_index = _c_index(val_e, val_t, risk)
                    error = ""
                except Exception as exc:
                    c_index = float("nan")
                    details = {}
                    error = str(exc)
                rows.append({
                    "method": method,
                    "feature_set": feature_set,
                    "fold": fold,
                    "c_index": c_index,
                    "n_train": len(train_kept),
                    "n_val": len(val_kept),
                    "n_train_events": int(train_e.sum()),
                    "n_val_events": int(val_e.sum()),
                    "details": json.dumps(details, ensure_ascii=True),
                    "error": error,
                })
                print(f"{method} {feature_set} fold={fold} c_index={c_index:.4f}", flush=True)

    results_dir = Path("evaluation/results")
    tables_dir = Path("manuscript/tables")
    results_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(results_dir / "tcga_survival_baselines_extended.csv", index=False)

    summary = (
        result.groupby(["method", "feature_set"], dropna=False)
        .agg(
            c_index_mean=("c_index", "mean"),
            c_index_std=("c_index", "std"),
            n_folds=("c_index", "count"),
            mean_n_val=("n_val", "mean"),
            mean_n_val_events=("n_val_events", "mean"),
        )
        .reset_index()
    )
    summary["c_index"] = summary.apply(
        lambda row: f"{row.c_index_mean:.3f} +/- {row.c_index_std:.3f}"
        if pd.notna(row.c_index_std)
        else f"{row.c_index_mean:.3f}",
        axis=1,
    )
    summary.to_csv(results_dir / "tcga_survival_baselines_extended_summary.csv", index=False)
    summary.to_csv(tables_dir / "table_tcga_survival_baselines_extended.csv", index=False)


if __name__ == "__main__":
    main()

