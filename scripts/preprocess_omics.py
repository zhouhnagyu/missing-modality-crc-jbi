"""Preprocess omics and clinical data for all cohorts.

Usage:
    python scripts/preprocess_omics.py --config configs/default.yaml --cohort tcga
    python scripts/preprocess_omics.py --config configs/default.yaml --cohort surgen
    python scripts/preprocess_omics.py --config configs/default.yaml --cohort all
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
try:
    import requests
except Exception:  # pragma: no cover - optional online dependency
    requests = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.clinical_utils import build_clinical_feature_frame, encode_clinical, extract_labels, standardize_clinical
from utils.omics_utils import (
    filter_low_expression,
    impute_missing,
    load_expression_matrix,
    normalize_omics,
    select_variable_features,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _infer_matrix_format(path: Path) -> str:
    if path.suffix.lower() == ".csv":
        return "csv"
    if path.suffix.lower() in {".tsv", ".txt"}:
        return "tsv"
    if path.suffix.lower() in {".h5", ".hdf5", ".hdf"}:
        return "h5"
    return "auto"


def _find_first_matching_file(base_dir: Path, keywords: tuple[str, ...], extensions: tuple[str, ...]) -> Path | None:
    if not base_dir.exists():
        return None

    candidates = []
    for path in base_dir.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in extensions and not ("" in extensions and suffix == ""):
            continue
        normalized_name = path.stem.lower()
        if suffix == ".gz":
            normalized_name = path.name.lower()
        if all(keyword in normalized_name for keyword in keywords):
            candidates.append(path)
    if not candidates:
        return None
    return sorted(candidates)[0]


def _normalize_sample_id(sample_id: object, cohort: str) -> str:
    text = str(sample_id).strip().upper()
    if not text or text == "NAN":
        return ""
    if cohort == "tcga" and text.startswith("TCGA-"):
        text = text[:12]
    return "".join(char for char in text if char.isalnum())


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix in {".tsv", ".txt", ".maf"}:
        return pd.read_csv(path, sep="\t", low_memory=False)
    if suffix in {".cct", ".cbt", ""}:
        return pd.read_csv(path, sep="\t", low_memory=False)
    if suffix == ".gz" and path.name.lower().endswith(".maf.gz"):
        return pd.read_csv(path, sep="\t", compression="gzip", low_memory=False, comment="#")
    if suffix == ".gz":
        return pd.read_csv(path, sep="\t", compression="gzip", low_memory=False)
    return pd.read_csv(path, low_memory=False)


def _canonical_column_name(name: object) -> str:
    return "".join(char if char.isalnum() else "_" for char in str(name).strip().lower()).strip("_")


def _extract_biomarker_table(path: Path, cohort: str) -> pd.DataFrame | None:
    try:
        table = _read_table(path)
    except Exception:
        logger.debug("Skipping unreadable biomarker table %s", path, exc_info=True)
        return None

    if table.empty:
        return None

    canonical_columns = {_canonical_column_name(column): column for column in table.columns}
    if "attrib_name" in canonical_columns:
        attrib_col = canonical_columns["attrib_name"]
        sample_columns = [column for column in table.columns if column != attrib_col]
        subset = table[[attrib_col] + sample_columns].copy()
        subset[attrib_col] = subset[attrib_col].astype(str)
        subset["gene"] = subset[attrib_col].str.split("_").str[0].str.upper()
        subset = subset[subset["gene"].isin(["KRAS", "BRAF", "NRAS", "MMR"])]
        if subset.empty:
            return None
        value_matrix = subset.set_index("gene")[sample_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        value_matrix = value_matrix.groupby(level=0).max().transpose()
        value_matrix.index.name = "sample_id"
        value_matrix = value_matrix.rename(columns=str.lower).reset_index()
        value_matrix["sample_id"] = value_matrix["sample_id"].map(lambda value: _normalize_sample_id(value, cohort))
        return value_matrix

    sample_col = None
    for alias in ("sample_id", "case_id", "patient_id", "submitter_id", "tumor_sample_barcode", "aliquot_id", "ppid", "id"):
        if alias in canonical_columns:
            sample_col = canonical_columns[alias]
            break

    if {"hugo_symbol", "tumor_sample_barcode"}.issubset(canonical_columns):
        gene_col = canonical_columns["hugo_symbol"]
        sample_col = canonical_columns["tumor_sample_barcode"]
        subset = table[[sample_col, gene_col]].copy()
        subset["sample_id"] = subset[sample_col].map(lambda value: _normalize_sample_id(value, cohort))
        subset["gene"] = subset[gene_col].astype(str).str.strip().str.upper()
        subset = subset[subset["gene"].isin(["KRAS", "BRAF", "NRAS"])]
        if subset.empty:
            return None
        subset["value"] = 1
        pivot = subset.pivot_table(index="sample_id", columns="gene", values="value", aggfunc="max", fill_value=0)
        pivot = pivot.rename(columns={"KRAS": "kras", "BRAF": "braf", "NRAS": "nras"})
        return pivot.reset_index()

    if sample_col is None:
        return None

    selected_columns = {"sample_id": sample_col}
    for biomarker in ("kras", "braf", "nras", "mmr", "msi_status", "cms_subtype"):
        aliases = {
            biomarker,
            f"{biomarker}_status",
            f"{biomarker}_mutation",
            f"{biomarker}_mutated",
            f"{biomarker}_binary",
        }
        for alias in aliases:
            if alias in canonical_columns:
                selected_columns[biomarker] = canonical_columns[alias]
                break

    if len(selected_columns) == 1:
        return None

    extracted = table[list(selected_columns.values())].copy()
    extracted.columns = list(selected_columns.keys())
    extracted["sample_id"] = extracted["sample_id"].map(lambda value: _normalize_sample_id(value, cohort))
    extracted = extracted[extracted["sample_id"] != ""]
    extracted = extracted.drop_duplicates(subset="sample_id")
    return extracted


def _merge_biomarker_labels(clinical_df: pd.DataFrame, raw_dir: Path, cohort: str) -> pd.DataFrame:
    if cohort == "tcga":
        merged = clinical_df.copy()
        merged["sample_id"] = merged.index.map(lambda value: _normalize_sample_id(value, cohort))
        merged = merged.reset_index(drop=True)

        tcga_survival = _build_tcga_survival_table(raw_dir)
        if tcga_survival is not None and not tcga_survival.empty:
            merged = merged.merge(tcga_survival, on="sample_id", how="left", suffixes=("", "_gdc"))
            for column in ("case_id", "vital_status", "days_to_death", "days_to_last_follow_up", "days_to_recurrence"):
                gdc_column = f"{column}_gdc"
                if gdc_column not in merged.columns:
                    continue
                if column in merged.columns:
                    merged[column] = merged[column].combine_first(merged[gdc_column])
                else:
                    merged[column] = merged[gdc_column]
                merged = merged.drop(columns=[gdc_column])

        tcga_mutation = _build_tcga_mutation_table(raw_dir)
        if tcga_mutation is not None and not tcga_mutation.empty:
            merged = merged.merge(tcga_mutation, on="sample_id", how="left")

        return merged.set_index("sample_id", drop=False)

    candidate_extensions = {".csv", ".tsv", ".txt", ".xls", ".xlsx", ".maf", ".gz", ".cbt", ".cct", ".tsi"}
    biomarker_frames: list[pd.DataFrame] = []
    biomarker_tokens = ("mutation", "kras", "braf", "nras", "mmr", "msi", "cms")

    for path in raw_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in candidate_extensions:
            continue
        normalized_name = path.name.lower()
        if not any(token in normalized_name for token in biomarker_tokens):
            continue
        extracted = _extract_biomarker_table(path, cohort)
        if extracted is not None and not extracted.empty:
            biomarker_frames.append(extracted)

    if not biomarker_frames:
        return clinical_df

    merged = clinical_df.copy()
    merged["sample_id"] = merged.index.map(lambda value: _normalize_sample_id(value, cohort))
    merged = merged.reset_index(drop=True)

    for frame in biomarker_frames:
        merged = merged.merge(frame, on="sample_id", how="left", suffixes=("", "_extra"))
        extra_columns = [column for column in merged.columns if column.endswith("_extra")]
        for extra_column in extra_columns:
            base_column = extra_column[:-6]
            if base_column in merged.columns:
                merged[base_column] = merged[base_column].combine_first(merged[extra_column])
            else:
                merged[base_column] = merged[extra_column]
            merged = merged.drop(columns=[extra_column])

    merged = merged.set_index("sample_id", drop=False)
    return merged


def _resolve_omics_root(config, project_root: Path, cohort: str) -> Path:
    configured_omics_dir = getattr(getattr(config.data, "omics_dirs", {}), cohort, None)
    if configured_omics_dir:
        return Path(str(configured_omics_dir)).expanduser().resolve()

    configured_raw_dir = getattr(getattr(config.data, "raw_dirs", {}), cohort, None)
    if configured_raw_dir:
        return Path(str(configured_raw_dir)).expanduser().resolve()

    return project_root / "data" / cohort


def _looks_like_gene_identifier(value: object) -> bool:
    text = str(value).strip().upper()
    if not text:
        return False
    return text.startswith("ENSG") or text.startswith("ENSP") or text.startswith("ENST") or text.startswith("A_") or (text[0].isalpha() and len(text) <= 15)


def _looks_like_sample_identifier(value: object) -> bool:
    text = str(value).strip().upper()
    if not text:
        return False
    if text.startswith("TCGA-"):
        return True
    if any(char.isdigit() for char in text) and any(char.isalpha() for char in text):
        return True
    return False


def _ensure_sample_matrix(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    index_gene_ratio = np.mean([_looks_like_gene_identifier(index) for index in df.index[: min(len(df.index), 50)]])
    column_sample_ratio = np.mean([_looks_like_sample_identifier(column) for column in df.columns[: min(len(df.columns), 50)]])
    index_sample_ratio = np.mean([_looks_like_sample_identifier(index) for index in df.index[: min(len(df.index), 50)]])

    if index_gene_ratio > 0.5 and column_sample_ratio > 0.5 and index_sample_ratio < 0.5:
        return df.transpose()
    return df


def _load_clinical_table(clinical_path: Path, cohort: str) -> pd.DataFrame:
    clinical_suffix = clinical_path.suffix.lower()
    if clinical_suffix in {".xls", ".xlsx"}:
        clinical_df = pd.read_excel(clinical_path)
        if "sample_id" not in clinical_df.columns and "PPID" in clinical_df.columns:
            clinical_df = clinical_df.rename(columns={"PPID": "sample_id"})
        elif "sample_id" not in clinical_df.columns and clinical_df.columns.size > 0:
            clinical_df = clinical_df.rename(columns={clinical_df.columns[0]: "sample_id"})
        return clinical_df

    read_kwargs = {"sep": "\t"} if clinical_suffix in {".tsv", ".txt", ""} else {}
    clinical_df = pd.read_csv(clinical_path, **read_kwargs)
    if cohort == "cptac" and "attrib_name" in clinical_df.columns:
        clinical_df = clinical_df.set_index("attrib_name").transpose().reset_index().rename(columns={"index": "sample_id"})
    else:
        if "sample_id" not in clinical_df.columns:
            clinical_df = clinical_df.set_index(clinical_df.columns[0]).reset_index().rename(columns={"index": "sample_id"})
    return clinical_df


def _load_cptac_clinical_tables(raw_dir: Path) -> pd.DataFrame:
    clinical_tsi = _find_first_matching_file(raw_dir, ("clinical",), (".tsi", ".tsv", ".txt"))
    if clinical_tsi is None:
        raise FileNotFoundError("CPTAC clinical.tsi not found")

    base_df = pd.read_csv(clinical_tsi, sep="\t")
    base_df = base_df.set_index("attrib_name").transpose().reset_index().rename(columns={"index": "sample_id"})
    base_df["sample_id"] = base_df["sample_id"].map(lambda value: _normalize_sample_id(value, "cptac"))
    base_df = base_df[base_df["sample_id"] != ""].drop_duplicates(subset="sample_id")

    one_year_xls = _find_first_matching_file(raw_dir, ("clinical", "data"), (".xls", ".xlsx"))
    if one_year_xls is not None:
        outcome_df = pd.read_excel(one_year_xls)
        rename_map = {}
        if "PPID" in outcome_df.columns:
            rename_map["PPID"] = "sample_id"
        selected_columns = [column for column in outcome_df.columns if column in {
            "PPID",
            "Date of Last Contact (Do not answer if patient is deceased)",
            "Vital Status (at time of last contact)",
            "Date of Death",
            "Tumor Status (at time of last contact or death)",
            "New Tumor Event After Initial Treatment",
            "Date of New Tumor Event After Initial Treatment",
            "AJCC Tumor Stage",
            "Pathologic Spread: Primary Tumor (pT)",
            "Pathologic Spread: Lymph Nodes (pN)",
        }]
        if selected_columns:
            outcome_df = outcome_df[selected_columns].rename(columns=rename_map)
            outcome_df["sample_id"] = outcome_df["sample_id"].map(lambda value: _normalize_sample_id(value, "cptac"))
            outcome_df = outcome_df[outcome_df["sample_id"] != ""].drop_duplicates(subset="sample_id")
            base_df = base_df.merge(outcome_df, on="sample_id", how="left", suffixes=("", "_one_year"))

    return base_df


def _build_tcga_rna_matrix(raw_dir: Path) -> pd.DataFrame | None:
    metadata_path = raw_dir / "metadata" / "rna_star_counts.csv"
    downloads_dir = raw_dir / "downloads" / "rna_star_counts"
    if not metadata_path.exists() or not downloads_dir.exists():
        return None

    manifest = pd.read_csv(metadata_path)
    if manifest.empty:
        return None

    rows: list[pd.Series] = []
    sample_ids: list[str] = []
    for row in manifest.itertuples(index=False):
        file_name = getattr(row, "file_name", None)
        case_submitter_id = getattr(row, "case_submitter_id", None)
        if not file_name or not case_submitter_id:
            continue
        file_path = downloads_dir / str(file_name)
        if not file_path.exists():
            continue

        gene_table = pd.read_csv(file_path, sep="\t", low_memory=False, comment="#")
        value_column = next(
            (column for column in ("tpm_unstranded", "fpkm_uq_unstranded", "fpkm_unstranded", "unstranded") if column in gene_table.columns),
            None,
        )
        if value_column is None:
            continue
        if "gene_name" not in gene_table.columns:
            continue

        gene_table = gene_table[~gene_table["gene_name"].isna()].copy()
        if "gene_type" in gene_table.columns:
            gene_table = gene_table[gene_table["gene_type"].astype(str).str.lower() == "protein_coding"]
        gene_table = gene_table[~gene_table["gene_name"].astype(str).str.startswith("N_")]
        series = pd.to_numeric(gene_table[value_column], errors="coerce")
        series.index = gene_table["gene_name"].astype(str)
        series = series.groupby(level=0).mean()
        rows.append(series)
        sample_ids.append(str(case_submitter_id))

    if not rows:
        return None

    matrix = pd.DataFrame(rows, index=sample_ids)
    matrix.index.name = "sample_id"
    matrix = matrix.groupby(level=0).mean()
    return matrix


def _build_tcga_mutation_table(raw_dir: Path) -> pd.DataFrame | None:
    metadata_path = raw_dir / "metadata" / "masked_somatic_mutation.csv"
    downloads_dir = raw_dir / "downloads" / "masked_somatic_mutation"
    if not metadata_path.exists() or not downloads_dir.exists():
        return None

    manifest = pd.read_csv(metadata_path)
    if manifest.empty:
        return None

    silent_classes = {"Silent", "Intron", "IGR", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "RNA", "lincRNA"}
    target_genes = ("KRAS", "BRAF", "NRAS")
    rows: list[dict[str, object]] = []

    for row in manifest.itertuples(index=False):
        file_name = getattr(row, "file_name", None)
        case_submitter_id = getattr(row, "case_submitter_id", None)
        if not file_name or not case_submitter_id:
            continue
        file_path = downloads_dir / str(file_name)
        if not file_path.exists():
            continue
        try:
            maf = pd.read_csv(
                file_path,
                sep="\t",
                compression="gzip",
                comment="#",
                low_memory=False,
                usecols=["Hugo_Symbol", "Variant_Classification"],
            )
        except ValueError:
            maf = pd.read_csv(file_path, sep="\t", compression="gzip", comment="#", low_memory=False)
        if maf.empty or "Hugo_Symbol" not in maf.columns:
            continue

        filtered = maf[maf["Hugo_Symbol"].isin(target_genes)].copy()
        if "Variant_Classification" in filtered.columns:
            filtered = filtered[~filtered["Variant_Classification"].isin(silent_classes)]
        present_genes = set(filtered["Hugo_Symbol"].astype(str).str.upper())
        rows.append(
            {
                "sample_id": _normalize_sample_id(case_submitter_id, "tcga"),
                "kras": int("KRAS" in present_genes),
                "braf": int("BRAF" in present_genes),
                "nras": int("NRAS" in present_genes),
            }
        )

    if not rows:
        return None

    mutation_df = pd.DataFrame(rows).drop_duplicates(subset="sample_id")
    return mutation_df


def _extract_tcga_diagnosis_value(diagnoses: object, field: str) -> float | None:
    if not isinstance(diagnoses, list):
        return None

    values: list[float] = []
    for diagnosis in diagnoses:
        if not isinstance(diagnosis, dict):
            continue
        value = diagnosis.get(field)
        if value is None or value == "":
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue

    if not values:
        return None
    return max(values)


def _build_tcga_survival_table(raw_dir: Path) -> pd.DataFrame | None:
    metadata_dir = raw_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    cache_path = metadata_dir / "tcga_survival_cases.csv"

    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        if not cached.empty and "sample_id" in cached.columns:
            cached["sample_id"] = cached["sample_id"].map(lambda value: _normalize_sample_id(value, "tcga"))
            cached = cached[cached["sample_id"] != ""].drop_duplicates(subset="sample_id")
            return cached

    if requests is None:
        logger.warning("requests is unavailable; cannot fetch TCGA survival metadata from GDC.")
        return None

    url = "https://api.gdc.cancer.gov/cases"
    filters = {
        "op": "in",
        "content": {
            "field": "project.project_id",
            "value": ["TCGA-COAD", "TCGA-READ"],
        },
    }
    fields = ",".join(
        [
            "case_id",
            "submitter_id",
            "project.project_id",
            "demographic.vital_status",
            "demographic.days_to_death",
            "diagnoses.days_to_last_follow_up",
            "diagnoses.days_to_recurrence",
        ]
    )

    rows: list[dict[str, object]] = []
    page_size = 200
    offset = 0
    total = None

    while total is None or offset < total:
        params = {
            "size": page_size,
            "from": offset,
            "format": "JSON",
            "fields": fields,
            "filters": json.dumps(filters),
        }
        response = requests.get(url, params=params, timeout=120)
        response.raise_for_status()
        payload = response.json()
        hits = payload.get("data", {}).get("hits", [])
        if total is None:
            total = int(payload.get("data", {}).get("pagination", {}).get("total", 0))
        if not hits:
            break

        for hit in hits:
            submitter_id = hit.get("submitter_id")
            if not submitter_id:
                continue
            demographic = hit.get("demographic") or {}
            rows.append(
                {
                    "sample_id": _normalize_sample_id(submitter_id, "tcga"),
                    "case_id": hit.get("case_id"),
                    "project_id": (hit.get("project") or {}).get("project_id"),
                    "vital_status": demographic.get("vital_status"),
                    "days_to_death": demographic.get("days_to_death"),
                    "days_to_last_follow_up": _extract_tcga_diagnosis_value(hit.get("diagnoses"), "days_to_last_follow_up"),
                    "days_to_recurrence": _extract_tcga_diagnosis_value(hit.get("diagnoses"), "days_to_recurrence"),
                }
            )

        offset += page_size

    if not rows:
        logger.warning("GDC API returned no TCGA survival rows.")
        return None

    survival_df = pd.DataFrame(rows).drop_duplicates(subset="sample_id")
    survival_df.to_csv(cache_path, index=False)
    logger.info("Cached TCGA survival metadata to %s", cache_path)
    return survival_df


def _save_feature_table(df: pd.DataFrame, path: Path) -> None:
    payload = {
        "sample_ids": df.index.astype(str).tolist(),
        "features": torch.tensor(df.to_numpy(dtype="float32"), dtype=torch.float32),
        "feature_names": list(df.columns.astype(str)),
    }
    torch.save(payload, path)


def _save_json_list(values: list[str], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(values, handle, ensure_ascii=False, indent=2)


def _clinical_feature_names(clinical_df: pd.DataFrame) -> list[str]:
    return list(build_clinical_feature_frame(clinical_df).columns.astype(str))


def preprocess_cohort(cohort: str, config) -> None:
    """Preprocess one cohort's omics + clinical data."""
    project_root = Path(config.get("_config_path", ".")).resolve().parent.parent if config.get("_config_path") else Path.cwd()
    raw_dir = _resolve_omics_root(config, project_root, cohort)
    processed_dir = project_root / Path(str(config.data.processed_dir)) / cohort
    processed_dir.mkdir(parents=True, exist_ok=True)

    matrix_extensions = (".csv", ".tsv", ".txt", ".h5", ".hdf5", ".hdf", ".cct", ".cbt", ".maf", ".gz", "")
    clinical_extensions = (".csv", ".tsv", ".txt", ".xls", ".xlsx", ".tsi")

    rna_path = None
    if cohort == "cptac":
        rna_path = _find_first_matching_file(raw_dir, ("transcript",), matrix_extensions)
    elif cohort != "tcga":
        rna_path = _find_first_matching_file(raw_dir, ("rna",), matrix_extensions)
        if rna_path is None:
            rna_path = _find_first_matching_file(raw_dir, ("expression",), matrix_extensions)
    if rna_path is not None:
        rna_df = load_expression_matrix(rna_path, format=_infer_matrix_format(rna_path))
        if cohort == "cptac":
            rna_df = rna_df.transpose()
            rna_df.index = rna_df.index.map(lambda value: _normalize_sample_id(value, cohort))
            rna_df = rna_df[~rna_df.index.duplicated(keep="first")]
        else:
            rna_df = _ensure_sample_matrix(rna_df)
        rna_df = filter_low_expression(rna_df, min_fraction=float(config.data.rna.min_expression_fraction))
        rna_df = normalize_omics(rna_df, log_transform=True, zscore=True)
        rna_df = select_variable_features(
            rna_df,
            n_features=int(config.data.rna.n_features),
            method=str(config.data.rna.selection_method),
        )
        _save_feature_table(rna_df, processed_dir / "rna_features.pt")
        _save_json_list(list(rna_df.columns.astype(str)), processed_dir / "rna_gene_names.json")
        logger.info("Saved RNA features for %s to %s", cohort, processed_dir / "rna_features.pt")
    elif cohort == "tcga":
        rna_df = _build_tcga_rna_matrix(raw_dir)
        if rna_df is not None and not rna_df.empty:
            rna_df = filter_low_expression(rna_df, min_fraction=float(config.data.rna.min_expression_fraction))
            rna_df = normalize_omics(rna_df, log_transform=True, zscore=True)
            rna_df = select_variable_features(
                rna_df,
                n_features=int(config.data.rna.n_features),
                method=str(config.data.rna.selection_method),
            )
            _save_feature_table(rna_df, processed_dir / "rna_features.pt")
            _save_json_list(list(rna_df.columns.astype(str)), processed_dir / "rna_gene_names.json")
            logger.info("Built TCGA RNA matrix from per-sample downloads for %s", cohort)
        else:
            logger.warning("No RNA expression matrix found for %s", cohort)
    else:
        logger.warning("No RNA expression matrix found for %s", cohort)

    if cohort == "cptac":
        prot_path = _find_first_matching_file(raw_dir, ("proteomics", "tumor"), matrix_extensions)
        if prot_path is None:
            prot_path = _find_first_matching_file(raw_dir, ("prot",), matrix_extensions)
        if prot_path is None:
            prot_path = _find_first_matching_file(raw_dir, ("protein",), matrix_extensions)
        if prot_path is not None:
            prot_df = load_expression_matrix(prot_path, format=_infer_matrix_format(prot_path))
            prot_df = prot_df.transpose()
            prot_df.index = prot_df.index.map(lambda value: _normalize_sample_id(value, cohort))
            prot_df = prot_df[~prot_df.index.duplicated(keep="first")]
            prot_df = impute_missing(
                prot_df,
                method=str(config.data.prot.imputation),
                k=int(config.data.prot.imputation_k),
            )
            prot_df = normalize_omics(prot_df, log_transform=True, zscore=True)
            prot_df = select_variable_features(
                prot_df,
                n_features=int(config.data.prot.n_features),
                method=str(config.data.prot.selection_method),
            )
            _save_feature_table(prot_df, processed_dir / "prot_features.pt")
            _save_json_list(list(prot_df.columns.astype(str)), processed_dir / "prot_names.json")
            logger.info("Saved proteomics features for %s to %s", cohort, processed_dir / "prot_features.pt")
        else:
            logger.warning("No proteomics matrix found for %s", cohort)

    if cohort == "cptac":
        clinical_df = _load_cptac_clinical_tables(raw_dir)
    else:
        clinical_path = _find_first_matching_file(raw_dir, ("clinical",), clinical_extensions)
        if clinical_path is None:
            clinical_path = _find_first_matching_file(raw_dir, ("meta",), clinical_extensions)
        if clinical_path is None:
            logger.warning("No clinical table found for %s", cohort)
            return
        clinical_df = _load_clinical_table(clinical_path, cohort)
    clinical_df = standardize_clinical(clinical_df, cohort=cohort)
    clinical_df = _merge_biomarker_labels(clinical_df, raw_dir=raw_dir, cohort=cohort)
    clinical_tensor = encode_clinical(clinical_df)
    clinical_payload = {
        "sample_ids": clinical_df.index.astype(str).tolist(),
        "features": clinical_tensor,
        "feature_names": _clinical_feature_names(clinical_df),
    }
    torch.save(clinical_payload, processed_dir / "clinical_features.pt")

    labels = extract_labels(clinical_df)
    labels["sample_ids"] = clinical_df.index.astype(str).tolist()
    torch.save(labels, processed_dir / "labels.pt")
    logger.info("Saved clinical features and labels for %s", cohort)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--cohort", type=str, required=True)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    config._config_path = args.config
    cohorts = ["tcga", "cptac", "surgen"] if args.cohort == "all" else [args.cohort]
    for cohort in cohorts:
        logger.info(f"Preprocessing {cohort}")
        preprocess_cohort(cohort, config)


if __name__ == "__main__":
    main()

