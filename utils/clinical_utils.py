from pathlib import Path

import re

import pandas as pd
import torch


STANDARD_COLUMNS = {
    "age": "age",
    "age_at_diagnosis_days": "age",
    "sex": "sex",
    "gender": "sex",
    "stage": "stage",
    "subsite": "tumor_location",
    "ajcc_pathologic_stage": "stage",
    "grade": "grade",
    "tumor_location": "tumor_location",
    "primary_site": "tumor_location",
}


_COLUMN_ALIASES = {
    "sample_id": {"sample_id", "case_id", "patient_id", "submitter_id", "tumor_sample_id", "aliquot_id"},
    "os_time": {
        "os_time",
        "os_days",
        "overall_survival_days",
        "days_to_death",
        "days_to_last_follow_up",
        "overall_survival_time",
    },
    "os_event": {"os_event", "vital_status", "overall_survival_status", "death_event"},
    "dfs_time": {
        "dfs_time",
        "disease_free_survival_days",
        "days_to_recurrence",
        "progression_free_survival_days",
        "recurrence_free_survival_days",
    },
    "dfs_event": {"dfs_event", "recurrence_status", "progression_free_status", "disease_free_status"},
    "msi_status": {"msi_status", "msi", "microsatellite_status", "microsatellite_instability"},
    "cms_subtype": {"cms_subtype", "cms", "cms_label", "consensus_molecular_subtype"},
    "kras": {"kras", "kras_status", "kras_mutation", "kras_mutated", "kras_binary"},
    "braf": {"braf", "braf_status", "braf_mutation", "braf_mutated", "braf_binary"},
    "nras": {"nras", "nras_status", "nras_mutation", "nras_mutated", "nras_binary"},
    "mmr": {"mmr", "mmr_status", "mmr_binary", "mismatch_repair", "mismatch_repair_status"},
}

_STAGE_MAP = {
    "0": 0.0,
    "i": 1.0,
    "ia": 1.0,
    "ib": 1.0,
    "ic": 1.0,
    "1": 1.0,
    "ii": 2.0,
    "iia": 2.0,
    "iib": 2.0,
    "iic": 2.0,
    "2": 2.0,
    "iii": 3.0,
    "iiia": 3.0,
    "iiib": 3.0,
    "iiic": 3.0,
    "3": 3.0,
    "iv": 4.0,
    "iva": 4.0,
    "ivb": 4.0,
    "ivc": 4.0,
    "4": 4.0,
}

_GRADE_MAP = {
    "g1": 1.0,
    "grade 1": 1.0,
    "well differentiated": 1.0,
    "low grade": 1.0,
    "1": 1.0,
    "g2": 2.0,
    "grade 2": 2.0,
    "moderately differentiated": 2.0,
    "intermediate grade": 2.0,
    "2": 2.0,
    "g3": 3.0,
    "grade 3": 3.0,
    "poorly differentiated": 3.0,
    "high grade": 3.0,
    "3": 3.0,
}

_LOCATION_KEYWORDS = {
    "right": ("right", "ascending", "cecum", "caecum", "hepatic", "hepatix"),
    "left": ("left", "descending", "sigmoid", "splenic", "transverse", "tranverse"),
    "rectum": ("rect", "rectosigmoid"),
}

_CLINICAL_FEATURE_COLUMNS = [
    "age",
    "stage",
    "grade",
    "sex_female",
    "sex_male",
    "sex_unknown",
    "tumor_location_right",
    "tumor_location_left",
    "tumor_location_rectum",
    "tumor_location_unknown",
]


def _normalize_column_name(name: str) -> str:
    normalized = name.strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    return normalized.strip("_")


def _sample_id_column_score(values: pd.Series, cohort: str) -> float:
    series = values.astype(str).str.strip()
    if cohort == "tcga":
        return float(series.str.startswith("TCGA-").mean())
    if cohort == "cptac":
        return float(series.str.match(r"^\d{2}[A-Z]{2}\d{3}$").mean())
    return float(series.str.len().between(4, 20).mean())


def _canonicalize_columns(columns: list[str]) -> dict[str, str]:
    rename_map: dict[str, str] = {}
    for column in columns:
        normalized = _normalize_column_name(column)
        canonical = STANDARD_COLUMNS.get(normalized, normalized)
        if normalized in _COLUMN_ALIASES["sample_id"]:
            canonical = "sample_id"
        rename_map[column] = canonical
    return rename_map


def _parse_stage(value) -> float:
    if pd.isna(value):
        return float("nan")
    text = str(value).strip().lower()
    text = text.replace("stage", "").strip()
    text = re.sub(r"[^a-z0-9]+", "", text)
    return _STAGE_MAP.get(text, float("nan"))


def _parse_grade(value) -> float:
    if pd.isna(value):
        return float("nan")
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return _GRADE_MAP.get(text, pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0])


def _parse_location(value) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    for label, keywords in _LOCATION_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            return label
    return text if text else None


def _find_column(df: pd.DataFrame, canonical_name: str) -> str | None:
    if canonical_name in df.columns:
        return canonical_name
    aliases = _COLUMN_ALIASES.get(canonical_name, set())
    for column in df.columns:
        if _normalize_column_name(column) in aliases:
            return column
    return None


def _encode_event(value) -> float:
    if pd.isna(value):
        return 0.0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"dead", "deceased", "yes", "true", "1", "event", "recurred", "progressed"}:
            return 1.0
        if text in {"alive", "living", "no", "false", "0", "censored", "disease free", "disease_free"}:
            return 0.0
    try:
        return float(value > 0)
    except TypeError:
        return 0.0


def _encode_msi(value) -> int:
    if pd.isna(value):
        return -1
    text = str(value).strip().lower()
    if text in {"1", "msi", "msi-h", "msi_high", "high", "instable", "unstable"}:
        return 1
    if text in {"0", "mss", "msi-l", "stable", "low"}:
        return 0
    return -1


def _encode_cms(value) -> int:
    if pd.isna(value):
        return -1
    text = str(value).strip().lower().replace("-", "").replace("_", "")
    mapping = {"cms1": 0, "cms2": 1, "cms3": 2, "cms4": 3, "1": 0, "2": 1, "3": 2, "4": 3}
    return mapping.get(text, -1)


def _encode_binary_biomarker(value) -> int:
    if pd.isna(value):
        return -1
    if isinstance(value, str):
        text = value.strip().lower().replace("-", "_").replace(" ", "_")
        positive_tokens = {
            "1",
            "yes",
            "true",
            "mut",
            "mutant",
            "mutated",
            "altered",
            "positive",
            "deficient",
            "dmmr",
            "loss",
            "loss_of_expression",
        }
        negative_tokens = {
            "0",
            "no",
            "false",
            "wt",
            "wildtype",
            "wild_type",
            "negative",
            "proficient",
            "pmmr",
            "intact",
            "normal",
        }
        if text in positive_tokens:
            return 1
        if text in negative_tokens:
            return 0
    try:
        return int(float(value) > 0)
    except (TypeError, ValueError):
        return -1


def standardize_clinical(df: pd.DataFrame, cohort: str) -> pd.DataFrame:
    """Map cohort-specific column names to standard names.

    Standard columns: age, sex, stage (I-IV->1-4), grade (1-3),
    tumor_location (right/left/rectum).
    """
    standardized = df.copy()
    standardized = standardized.rename(columns=_canonicalize_columns(list(standardized.columns)))

    if "sample_id" in standardized.columns and standardized.columns.tolist().count("sample_id") > 1:
        sample_id_columns = standardized.loc[:, standardized.columns == "sample_id"].copy()
        ordered_columns = sorted(
            range(sample_id_columns.shape[1]),
            key=lambda idx: _sample_id_column_score(sample_id_columns.iloc[:, idx], cohort),
            reverse=True,
        )
        sample_id_columns = sample_id_columns.iloc[:, ordered_columns]
        merged_sample_id = sample_id_columns.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA}).bfill(axis=1).iloc[:, 0]
        standardized = standardized.loc[:, standardized.columns != "sample_id"].copy()
        standardized.insert(0, "sample_id", merged_sample_id)

    if "sample_id" not in standardized.columns:
        standardized.insert(0, "sample_id", standardized.index.astype(str))
    standardized["sample_id"] = standardized["sample_id"].astype(str)
    standardized = standardized.drop_duplicates(subset="sample_id").set_index("sample_id", drop=False)

    if "age" in standardized.columns:
        standardized["age"] = pd.to_numeric(standardized["age"], errors="coerce")
    if "sex" in standardized.columns:
        standardized["sex"] = standardized["sex"].astype(str).str.strip().str.lower()
    if "stage" in standardized.columns:
        standardized["stage"] = standardized["stage"].map(_parse_stage)
    if "grade" in standardized.columns:
        standardized["grade"] = standardized["grade"].map(_parse_grade)
    if "tumor_location" in standardized.columns:
        standardized["tumor_location"] = standardized["tumor_location"].map(_parse_location)

    return standardized


def encode_clinical(df: pd.DataFrame) -> torch.Tensor:
    """One-hot encode categorical + standard-scale numeric features.

    Returns:
        (N, D_clin) float tensor
    """
    encoded = build_clinical_feature_frame(df)
    return torch.tensor(encoded.to_numpy(dtype="float32"), dtype=torch.float32)


def build_clinical_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    feature_columns = [column for column in ("age", "stage", "grade", "sex", "tumor_location") if column in df.columns]
    encoded = df.loc[:, feature_columns].copy() if feature_columns else pd.DataFrame(index=df.index)

    numeric_columns = [column for column in ("age", "stage", "grade") if column in encoded.columns]
    for column in numeric_columns:
        encoded[column] = pd.to_numeric(encoded[column], errors="coerce")
        median = encoded[column].median() if not encoded[column].dropna().empty else 0.0
        encoded[column] = encoded[column].fillna(median)

    if numeric_columns:
        means = encoded[numeric_columns].mean(axis=0)
        stds = encoded[numeric_columns].std(axis=0, ddof=0).replace(0, 1.0)
        encoded[numeric_columns] = encoded[numeric_columns].subtract(means, axis=1).divide(stds, axis=1)

    sex_values = encoded["sex"].astype(str).str.lower() if "sex" in encoded.columns else pd.Series("unknown", index=df.index)
    sex_values = sex_values.where(sex_values.isin({"female", "male"}), "unknown")
    location_values = encoded["tumor_location"].astype(str).str.lower() if "tumor_location" in encoded.columns else pd.Series("unknown", index=df.index)
    location_values = location_values.where(location_values.isin({"right", "left", "rectum"}), "unknown")

    feature_frame = pd.DataFrame(index=df.index)
    feature_frame["age"] = encoded["age"] if "age" in encoded.columns else 0.0
    feature_frame["stage"] = encoded["stage"] if "stage" in encoded.columns else 0.0
    feature_frame["grade"] = encoded["grade"] if "grade" in encoded.columns else 0.0
    feature_frame["sex_female"] = (sex_values == "female").astype(float)
    feature_frame["sex_male"] = (sex_values == "male").astype(float)
    feature_frame["sex_unknown"] = (sex_values == "unknown").astype(float)
    feature_frame["tumor_location_right"] = (location_values == "right").astype(float)
    feature_frame["tumor_location_left"] = (location_values == "left").astype(float)
    feature_frame["tumor_location_rectum"] = (location_values == "rectum").astype(float)
    feature_frame["tumor_location_unknown"] = (location_values == "unknown").astype(float)

    return feature_frame.loc[:, _CLINICAL_FEATURE_COLUMNS]


def extract_labels(df: pd.DataFrame) -> dict[str, torch.Tensor]:
    """Extract survival and molecular labels.

    Returns dict with keys:
        os_time, os_event, dfs_time, dfs_event,
        msi_status (0=MSS, 1=MSI-H, -1=unknown),
        cms_subtype (0-3, -1=unknown),
        kras / braf / nras / mmr (0=negative, 1=positive, -1=unknown)
    """
    labels: dict[str, torch.Tensor] = {}

    os_time_col = _find_column(df, "os_time")
    os_event_col = _find_column(df, "os_event")
    dfs_time_col = _find_column(df, "dfs_time")
    dfs_event_col = _find_column(df, "dfs_event")
    msi_col = _find_column(df, "msi_status")
    cms_col = _find_column(df, "cms_subtype")
    kras_col = _find_column(df, "kras")
    braf_col = _find_column(df, "braf")
    nras_col = _find_column(df, "nras")
    mmr_col = _find_column(df, "mmr")

    os_time = pd.to_numeric(df[os_time_col], errors="coerce") if os_time_col else pd.Series(0.0, index=df.index)
    if os_time_col == "days_to_death" and "days_to_last_follow_up" in df.columns:
        fallback = pd.to_numeric(df["days_to_last_follow_up"], errors="coerce")
        os_time = os_time.fillna(fallback)
    os_time = os_time.fillna(os_time.median() if not os_time.dropna().empty else 0.0)

    dfs_time = pd.to_numeric(df[dfs_time_col], errors="coerce") if dfs_time_col else pd.Series(0.0, index=df.index)
    dfs_time = dfs_time.fillna(dfs_time.median() if not dfs_time.dropna().empty else 0.0)

    os_event = df[os_event_col].map(_encode_event) if os_event_col else pd.Series(0.0, index=df.index)
    dfs_event = df[dfs_event_col].map(_encode_event) if dfs_event_col else pd.Series(0.0, index=df.index)
    msi_status = df[msi_col].map(_encode_msi) if msi_col else pd.Series(-1, index=df.index)
    cms_subtype = df[cms_col].map(_encode_cms) if cms_col else pd.Series(-1, index=df.index)
    kras = df[kras_col].map(_encode_binary_biomarker) if kras_col else pd.Series(-1, index=df.index)
    braf = df[braf_col].map(_encode_binary_biomarker) if braf_col else pd.Series(-1, index=df.index)
    nras = df[nras_col].map(_encode_binary_biomarker) if nras_col else pd.Series(-1, index=df.index)
    mmr = df[mmr_col].map(_encode_binary_biomarker) if mmr_col else pd.Series(-1, index=df.index)

    labels["os_time"] = torch.tensor(os_time.to_numpy(dtype="float32"), dtype=torch.float32)
    labels["os_event"] = torch.tensor(os_event.to_numpy(dtype="float32"), dtype=torch.float32)
    labels["dfs_time"] = torch.tensor(dfs_time.to_numpy(dtype="float32"), dtype=torch.float32)
    labels["dfs_event"] = torch.tensor(dfs_event.to_numpy(dtype="float32"), dtype=torch.float32)
    labels["msi_status"] = torch.tensor(msi_status.to_numpy(dtype="int64"), dtype=torch.long)
    labels["cms_subtype"] = torch.tensor(cms_subtype.to_numpy(dtype="int64"), dtype=torch.long)
    labels["kras"] = torch.tensor(kras.to_numpy(dtype="int64"), dtype=torch.long)
    labels["braf"] = torch.tensor(braf.to_numpy(dtype="int64"), dtype=torch.long)
    labels["nras"] = torch.tensor(nras.to_numpy(dtype="int64"), dtype=torch.long)
    labels["mmr"] = torch.tensor(mmr.to_numpy(dtype="int64"), dtype=torch.long)
    return labels

