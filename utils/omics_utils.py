from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    import h5py
except ImportError:  # pragma: no cover - optional dependency
    h5py = None

try:
    from sklearn.impute import KNNImputer
except ImportError:  # pragma: no cover - optional dependency
    KNNImputer = None


def _infer_format(path: Path, format: str) -> str:
    if format != "auto":
        return format.lower()

    suffix = path.suffix.lower()
    if suffix in {".csv"}:
        return "csv"
    if suffix in {".tsv", ".txt", ".cct", ".cbt", ".maf", ".gz", ""}:
        return "tsv"
    if suffix in {".h5", ".hdf5", ".hdf"}:
        return "h5"
    raise ValueError(f"Unsupported file format for {path}")


def load_expression_matrix(path: Path, format: str = "csv") -> pd.DataFrame:
    """Load gene expression or protein abundance matrix.

    Expected format: rows=samples, columns=genes/proteins.
    """
    inferred_format = _infer_format(path, format if format else "auto")
    if inferred_format == "csv":
        df = pd.read_csv(path, index_col=0)
    elif inferred_format == "tsv":
        df = pd.read_csv(path, sep="\t", index_col=0)
    elif inferred_format == "h5":
        try:
            df = pd.read_hdf(path)
        except (ValueError, OSError, ImportError):
            if h5py is None:
                raise ImportError("Reading HDF5 matrices requires either pandas HDF support or h5py")
            with h5py.File(path, "r") as handle:
                if "data" in handle:
                    data = np.asarray(handle["data"])
                    index = [item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in handle.get("index", range(data.shape[0]))]
                    columns = [
                        item.decode("utf-8") if isinstance(item, bytes) else str(item)
                        for item in handle.get("columns", range(data.shape[1]))
                    ]
                    df = pd.DataFrame(data, index=index, columns=columns)
                else:
                    first_dataset_name = next(name for name in handle.keys() if isinstance(handle[name], h5py.Dataset))
                    data = np.asarray(handle[first_dataset_name])
                    df = pd.DataFrame(data)
    else:
        raise ValueError(f"Unsupported format: {format}")

    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    return df.apply(pd.to_numeric, errors="coerce")


def filter_low_expression(df: pd.DataFrame, min_fraction: float = 0.1) -> pd.DataFrame:
    """Remove genes/proteins expressed in fewer than min_fraction of samples."""
    if df.empty:
        return df.copy()

    expressed_fraction = (df.fillna(0.0) > 0).mean(axis=0)
    keep_columns = expressed_fraction[expressed_fraction >= min_fraction].index
    return df.loc[:, keep_columns].copy()


def normalize_omics(df: pd.DataFrame, log_transform: bool = True, zscore: bool = True) -> pd.DataFrame:
    """Log2(x+1) transform and Z-score normalization per gene."""
    normalized = df.astype(float).copy()
    if normalized.empty:
        return normalized

    if log_transform:
        column_mins = normalized.min(axis=0)
        negative_offsets = column_mins.where(column_mins < 0, 0.0)
        normalized = normalized.subtract(negative_offsets, axis=1)
        normalized = np.log2(normalized + 1.0)

    if zscore:
        means = normalized.mean(axis=0)
        stds = normalized.std(axis=0, ddof=0).replace(0, 1.0)
        normalized = normalized.subtract(means, axis=1).divide(stds, axis=1)

    return normalized.fillna(0.0)


def select_variable_features(df: pd.DataFrame, n_features: int, method: str = "mad") -> pd.DataFrame:
    """Select top N most variable features by MAD or variance.

    Args:
        method: "mad" (median absolute deviation) or "var" (variance)
    """
    if n_features <= 0 or df.empty:
        return df.iloc[:, 0:0].copy()
    if n_features >= df.shape[1]:
        return df.copy()

    method = method.lower()
    if method == "mad":
        medians = df.median(axis=0)
        dispersion = (df.subtract(medians, axis=1)).abs().median(axis=0)
    elif method == "var":
        dispersion = df.var(axis=0, ddof=0)
    else:
        raise ValueError(f"Unsupported feature-selection method: {method}")

    selected_columns = dispersion.sort_values(ascending=False).head(n_features).index
    return df.loc[:, selected_columns].copy()


def impute_missing(df: pd.DataFrame, method: str = "knn", k: int = 10) -> pd.DataFrame:
    """Impute missing values. Used primarily for proteomics data.

    Args:
        method: "knn", "median", or "zero"
    """
    if df.empty or not df.isna().any().any():
        return df.copy()

    method = method.lower()
    if method == "zero":
        return df.fillna(0.0)
    if method == "median":
        return df.fillna(df.median(axis=0))
    if method != "knn":
        raise ValueError(f"Unsupported imputation method: {method}")

    if KNNImputer is None:
        return df.fillna(df.median(axis=0))

    imputer = KNNImputer(n_neighbors=k)
    imputed = imputer.fit_transform(df)
    return pd.DataFrame(imputed, index=df.index, columns=df.columns)

