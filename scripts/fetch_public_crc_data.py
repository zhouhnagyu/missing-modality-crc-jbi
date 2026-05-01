"""Fetch public CRC cohort manifests from official portals.

Currently this script focuses on official, publicly accessible metadata and
download manifests from the NCI Genomic Data Commons (GDC) for
TCGA-COAD/READ. It also writes a short source note for the other cohorts.

Usage:
    python scripts/fetch_public_crc_data.py
    python scripts/fetch_public_crc_data.py --output-dir data/public_manifests
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

GDC_FILES_URL = "https://api.gdc.cancer.gov/files"
GDC_CASES_URL = "https://api.gdc.cancer.gov/cases"
TCGA_PROJECTS = ["TCGA-COAD", "TCGA-READ"]

TCGA_FILE_SPECS = {
    "rna_star_counts": {
        "description": "Open RNA-Seq gene expression quantification files using STAR - Counts.",
        "filters": [
            {"field": "cases.project.project_id", "value": TCGA_PROJECTS},
            {"field": "files.data_category", "value": ["Transcriptome Profiling"]},
            {"field": "files.data_type", "value": ["Gene Expression Quantification"]},
            {"field": "files.analysis.workflow_type", "value": ["STAR - Counts"]},
            {"field": "files.access", "value": ["open"]},
        ],
    },
    "wsi_svs": {
        "description": "Open histopathology whole-slide image files in SVS format.",
        "filters": [
            {"field": "cases.project.project_id", "value": TCGA_PROJECTS},
            {"field": "files.data_format", "value": ["SVS"]},
            {"field": "files.access", "value": ["open"]},
        ],
    },
    "masked_somatic_mutation": {
        "description": "Open masked somatic mutation files.",
        "filters": [
            {"field": "cases.project.project_id", "value": TCGA_PROJECTS},
            {"field": "files.data_category", "value": ["Simple Nucleotide Variation"]},
            {"field": "files.data_type", "value": ["Masked Somatic Mutation"]},
            {"field": "files.access", "value": ["open"]},
        ],
    },
}


def _and_filter(clauses: list[dict]) -> dict:
    return {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": clause["field"], "value": clause["value"]}}
            for clause in clauses
        ],
    }


def _get_json(url: str, params: dict) -> dict:
    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()
    return response.json()


def fetch_tcga_file_manifest(spec_name: str, spec: dict) -> pd.DataFrame:
    filters = _and_filter(spec["filters"])
    params = {
        "filters": json.dumps(filters),
        "format": "JSON",
        "size": "10000",
        "fields": ",".join(
            [
                "file_id",
                "file_name",
                "data_category",
                "data_type",
                "data_format",
                "access",
                "experimental_strategy",
                "analysis.workflow_type",
                "cases.submitter_id",
                "cases.project.project_id",
            ]
        ),
    }
    payload = _get_json(GDC_FILES_URL, params)
    hits = payload["data"]["hits"]
    rows = []
    for item in hits:
        cases = item.get("cases") or [{}]
        for case in cases:
            rows.append(
                {
                    "file_id": item.get("file_id") or item.get("id"),
                    "file_name": item.get("file_name"),
                    "project_id": case.get("project", {}).get("project_id"),
                    "case_submitter_id": case.get("submitter_id"),
                    "data_category": item.get("data_category"),
                    "data_type": item.get("data_type"),
                    "data_format": item.get("data_format"),
                    "experimental_strategy": item.get("experimental_strategy"),
                    "workflow_type": item.get("analysis", {}).get("workflow_type"),
                    "access": item.get("access"),
                    "download_url": f"https://api.gdc.cancer.gov/data/{item.get('file_id') or item.get('id')}",
                }
            )
    return pd.DataFrame(rows).sort_values(["project_id", "case_submitter_id", "file_name"]).reset_index(drop=True)


def fetch_tcga_cases() -> pd.DataFrame:
    filters = {"op": "in", "content": {"field": "project.project_id", "value": TCGA_PROJECTS}}
    params = {
        "filters": json.dumps(filters),
        "format": "JSON",
        "size": "5000",
        "fields": ",".join(
            [
                "submitter_id",
                "project.project_id",
                "demographic.gender",
                "demographic.race",
                "demographic.ethnicity",
                "diagnoses.age_at_diagnosis",
                "diagnoses.primary_diagnosis",
                "diagnoses.ajcc_pathologic_stage",
                "diagnoses.days_to_last_follow_up",
                "diagnoses.days_to_recurrence",
                "diagnoses.last_known_disease_status",
                "exposures.alcohol_history",
                "exposures.cigarettes_per_day",
            ]
        ),
    }
    payload = _get_json(GDC_CASES_URL, params)
    rows = []
    for case in payload["data"]["hits"]:
        diagnosis = next(iter(case.get("diagnoses") or [{}]), {})
        exposure = next(iter(case.get("exposures") or [{}]), {})
        rows.append(
            {
                "case_id": case.get("id"),
                "submitter_id": case.get("submitter_id"),
                "project_id": case.get("project", {}).get("project_id"),
                "gender": case.get("demographic", {}).get("gender"),
                "race": case.get("demographic", {}).get("race"),
                "ethnicity": case.get("demographic", {}).get("ethnicity"),
                "age_at_diagnosis_days": diagnosis.get("age_at_diagnosis"),
                "primary_diagnosis": diagnosis.get("primary_diagnosis"),
                "ajcc_pathologic_stage": diagnosis.get("ajcc_pathologic_stage"),
                "days_to_last_follow_up": diagnosis.get("days_to_last_follow_up"),
                "days_to_recurrence": diagnosis.get("days_to_recurrence"),
                "last_known_disease_status": diagnosis.get("last_known_disease_status"),
                "alcohol_history": exposure.get("alcohol_history"),
                "cigarettes_per_day": exposure.get("cigarettes_per_day"),
            }
        )
    return pd.DataFrame(rows).sort_values(["project_id", "submitter_id"]).reset_index(drop=True)


def write_source_notes(output_dir: Path, tcga_counts: dict[str, int]) -> None:
    note = f"""# Public CRC Data Notes

Generated by `scripts/fetch_public_crc_data.py`.

## Confirmed public sources

- TCGA-COAD/READ:
  - Official portal: https://gdc.cancer.gov/access-data/gdc-data-portal
  - Access policy: https://gdc.cancer.gov/access-data
  - Current manifest counts collected from the open GDC API:
    - RNA STAR counts: {tcga_counts.get("rna_star_counts", 0)}
    - WSI SVS files: {tcga_counts.get("wsi_svs", 0)}
    - Masked somatic mutation files: {tcga_counts.get("masked_somatic_mutation", 0)}
- CPTAC-CRC:
  - Proteomics portal landing page: https://proteomics.cancer.gov/data-portal
  - TCIA histopathology collection: https://www.cancerimagingarchive.net/collection/cptac-coad/
  - Note: CPTAC public data are split across PDC, GDC, and TCIA, so a single unified manifest was not generated here.
- Hancock:
  - The publicly indexed HANCOCK dataset we could verify is for head and neck cancer, not colorectal cancer.
  - We did not verify a public CRC Hancock cohort. Treat the Hancock CRC cohort in the proposal as non-public unless you have an institutional source.

## Important caveats

- TCGA open-access files can be downloaded directly from the `download_url` column or by building a GDC Transfer Tool manifest.
- Some genomics files in GDC and CPTAC may still require controlled access via dbGaP.
- CMS subtype labels are not a standard open field in GDC and will likely need a secondary annotation source or downstream derivation.
"""
    (output_dir / "README_public_sources.md").write_text(note, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "public_manifests"),
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    tcga_dir = output_dir / "tcga_crc"
    tcga_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    for spec_name, spec in TCGA_FILE_SPECS.items():
        df = fetch_tcga_file_manifest(spec_name, spec)
        counts[spec_name] = len(df)
        df.to_csv(tcga_dir / f"{spec_name}.csv", index=False)

    cases_df = fetch_tcga_cases()
    cases_df.to_csv(tcga_dir / "clinical_cases.csv", index=False)

    summary = pd.DataFrame(
        [
            {"artifact": key, "rows": value, "description": TCGA_FILE_SPECS[key]["description"]}
            for key, value in counts.items()
        ]
        + [{"artifact": "clinical_cases", "rows": len(cases_df), "description": "Case-level metadata from the GDC cases endpoint."}]
    )
    summary.to_csv(tcga_dir / "summary.csv", index=False)
    write_source_notes(output_dir, counts)
    print(f"Wrote manifests to {output_dir}")


if __name__ == "__main__":
    main()

