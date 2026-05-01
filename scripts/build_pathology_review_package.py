"""Build a blinded pathology review packet for WSI patch-cluster exemplars.

The packet is intended for independent review of model-derived patch clusters.
The blinded workbook hides model risk, attention weights, patient IDs, and raw
slide paths. A separate analysis key is written for internal linkage only.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


REVIEW_COLUMNS = [
    "Patch ID",
    "Cluster",
    "Patch image",
    "Tissue compartment",
    "Tumor present",
    "Necrosis",
    "Mucin",
    "Inflammation",
    "Artifact",
    "Dominant pattern / free-text diagnosis",
    "Confidence",
    "Review status",
    "Reviewer",
    "Comments",
]


def _copy_patch_images(export_df: pd.DataFrame, image_source_dir: Path, image_out_dir: Path) -> pd.DataFrame:
    image_out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    ok_df = export_df.loc[export_df["status"].astype(str).str.lower().eq("ok")].copy()
    ok_df = ok_df.sort_values(["cluster", "attention_weight"], ascending=[True, False]).reset_index(drop=True)

    for idx, row in ok_df.iterrows():
        patch_id = f"P{idx + 1:03d}"
        source_name = Path(str(row["export_path"])).name
        source_path = image_source_dir / source_name
        target_name = f"{patch_id}_cluster_{int(row['cluster'])}.png"
        target_path = image_out_dir / target_name
        if not source_path.exists():
            raise FileNotFoundError(f"Missing patch image: {source_path}")
        shutil.copy2(source_path, target_path)
        rows.append(
            {
                "patch_id": patch_id,
                "cluster": int(row["cluster"]),
                "review_image_relative_path": f"patch_images/{target_name}",
                "review_image_path": str(target_path),
                "sample_id": row.get("sample_id", ""),
                "risk_group": row.get("risk_group", ""),
                "risk": row.get("risk", ""),
                "attention_weight": row.get("attention_weight", ""),
                "patch_index": row.get("patch_index", ""),
                "coord_x": row.get("coord_x", ""),
                "coord_y": row.get("coord_y", ""),
                "raw_slide_path": row.get("raw_slide_path", ""),
                "original_export_path": str(source_path),
            }
        )
    return pd.DataFrame(rows)


def _resize_for_excel(path: Path, max_px: int = 160) -> tuple[int, int]:
    with Image.open(path) as img:
        width, height = img.size
    scale = min(max_px / max(width, height), 1.0)
    return int(width * scale), int(height * scale)


def _style_header(ws, row: int = 1) -> None:
    fill = PatternFill("solid", fgColor="1F4E79")
    font = Font(color="FFFFFF", bold=True)
    for cell in ws[row]:
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _autosize(ws, min_width: int = 12, max_width: int = 42) -> None:
    for col in range(1, ws.max_column + 1):
        letter = get_column_letter(col)
        width = min_width
        for cell in ws[letter]:
            value = "" if cell.value is None else str(cell.value)
            width = max(width, min(max_width, len(value) + 2))
        ws.column_dimensions[letter].width = width


def _write_blinded_workbook(packet_df: pd.DataFrame, cluster_df: pd.DataFrame, output_xlsx: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    instructions = [
        ["Purpose", "Blinded review of model-derived CRC WSI patch-cluster exemplars."],
        ["Blinding", "Patient IDs, risk scores, attention weights, raw slide paths, and outcome labels are intentionally hidden."],
        ["Review unit", "Each row in PatchReview is one exported patch crop."],
        ["Suggested fields", "Please annotate tissue compartment, tumor presence, necrosis, mucin, inflammation, artifact, confidence, and comments."],
        ["Status", "Set Review status to Reviewed when complete."],
        ["Important caveat", "Cluster names should not be treated as histologic diagnoses until reviewed."],
    ]
    for row in instructions:
        ws.append(row)
    _autosize(ws)

    ws = wb.create_sheet("PatchReview_Blinded")
    ws.append(REVIEW_COLUMNS)
    _style_header(ws)
    review_defaults = {
        "Tissue compartment": "",
        "Tumor present": "",
        "Necrosis": "",
        "Mucin": "",
        "Inflammation": "",
        "Artifact": "",
        "Dominant pattern / free-text diagnosis": "",
        "Confidence": "",
        "Review status": "Not reviewed",
        "Reviewer": "",
        "Comments": "",
    }
    for row_idx, row in packet_df.iterrows():
        excel_row = row_idx + 2
        values = [
            row["patch_id"],
            int(row["cluster"]),
            row["review_image_relative_path"],
            review_defaults["Tissue compartment"],
            review_defaults["Tumor present"],
            review_defaults["Necrosis"],
            review_defaults["Mucin"],
            review_defaults["Inflammation"],
            review_defaults["Artifact"],
            review_defaults["Dominant pattern / free-text diagnosis"],
            review_defaults["Confidence"],
            review_defaults["Review status"],
            review_defaults["Reviewer"],
            review_defaults["Comments"],
        ]
        ws.append(values)
        image_path = Path(row["review_image_path"])
        if image_path.exists():
            xl_img = XLImage(str(image_path))
            xl_img.width, xl_img.height = _resize_for_excel(image_path)
            ws.add_image(xl_img, f"C{excel_row}")
            ws.row_dimensions[excel_row].height = 125
    ws.freeze_panes = "A2"
    ws.column_dimensions["C"].width = 28
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="center", wrap_text=True)
    _autosize(ws)
    ws.column_dimensions["C"].width = 28

    ws = wb.create_sheet("ClusterSummary_Blinded")
    ws.append(["Cluster", "Number of reviewed patches", "Provisional cluster-level pattern", "Confidence", "Comments"])
    _style_header(ws)
    cluster_counts = packet_df.groupby("cluster").size().reset_index(name="n")
    for _, row in cluster_counts.iterrows():
        ws.append([int(row["cluster"]), int(row["n"]), "", "", ""])
    _autosize(ws)

    ws = wb.create_sheet("ModelClusterSummary")
    ws.append(["Cluster", "n_patches", "mean_risk", "high_risk_fraction", "mean_attention", "note"])
    _style_header(ws)
    if not cluster_df.empty:
        for _, row in cluster_df.iterrows():
            ws.append(
                [
                    row.get("cluster", ""),
                    row.get("n_patches", ""),
                    row.get("mean_risk", ""),
                    row.get("high_risk_fraction", ""),
                    row.get("mean_attention", ""),
                    "Model-derived summary; not a histologic diagnosis.",
                ]
            )
    _autosize(ws)

    ws = wb.create_sheet("Codebook")
    ws.append(["Field", "Recommended coding"])
    _style_header(ws)
    codebook = [
        ["Tissue compartment", "tumor / stroma / mucosa / necrosis / mucin / lymphoid / artifact / other"],
        ["Tumor present", "yes / no / uncertain"],
        ["Necrosis", "none / focal / extensive / uncertain"],
        ["Mucin", "none / focal / abundant / uncertain"],
        ["Inflammation", "none / mild / moderate / marked / uncertain"],
        ["Artifact", "none / blur / fold / pen / out-of-focus / other"],
        ["Confidence", "low / medium / high"],
        ["Review status", "Not reviewed / Reviewed / Exclude"],
    ]
    for row in codebook:
        ws.append(row)
    _autosize(ws)

    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_xlsx)


def _make_contact_sheet(packet_df: pd.DataFrame, output_png: Path, thumb_size: int = 180) -> None:
    clusters = sorted(packet_df["cluster"].unique().tolist())
    per_cluster = int(packet_df.groupby("cluster").size().max())
    width = per_cluster * thumb_size
    height = len(clusters) * (thumb_size + 32)
    sheet = Image.new("RGB", (width, height), "white")

    from PIL import ImageDraw

    draw = ImageDraw.Draw(sheet)
    for row_idx, cluster in enumerate(clusters):
        subset = packet_df.loc[packet_df["cluster"].eq(cluster)].reset_index(drop=True)
        y0 = row_idx * (thumb_size + 32)
        draw.text((4, y0 + 4), f"Cluster {cluster}", fill=(0, 0, 0))
        for col_idx, row in subset.iterrows():
            img = Image.open(row["review_image_path"]).convert("RGB")
            img.thumbnail((thumb_size, thumb_size))
            x = col_idx * thumb_size
            y = y0 + 28
            sheet.paste(img, (x, y))
            draw.text((x + 4, y + 4), str(row["patch_id"]), fill=(255, 255, 255))
    output_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_png)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export_manifest", default="manuscript/figures/wsi_patch_cluster_examples/export_manifest.csv")
    parser.add_argument("--cluster_table", default="manuscript/tables/table_wsi_patch_clusters.csv")
    parser.add_argument("--output_dir", default="outputs/pathology_review_20260426")
    args = parser.parse_args()

    output_dir = PROJECT_ROOT / args.output_dir
    image_source_dir = PROJECT_ROOT / "manuscript" / "figures" / "wsi_patch_cluster_examples"
    image_out_dir = output_dir / "patch_images"
    output_dir.mkdir(parents=True, exist_ok=True)

    export_df = pd.read_csv(PROJECT_ROOT / args.export_manifest)
    cluster_path = PROJECT_ROOT / args.cluster_table
    cluster_df = pd.read_csv(cluster_path) if cluster_path.exists() else pd.DataFrame()

    packet_df = _copy_patch_images(export_df, image_source_dir, image_out_dir)
    blind_manifest = packet_df[
        ["patch_id", "cluster", "review_image_relative_path"]
    ].rename(
        columns={
            "patch_id": "Patch ID",
            "cluster": "Cluster",
            "review_image_relative_path": "Patch image",
        }
    )
    blind_manifest.to_csv(output_dir / "blinded_patch_manifest.csv", index=False)
    analysis_key_df = packet_df.copy()
    analysis_key_df["review_image_path"] = analysis_key_df["review_image_relative_path"]
    analysis_key_df["original_export_path"] = analysis_key_df["original_export_path"].map(lambda p: f"source_patch_examples/{Path(str(p)).name}")
    analysis_key_df.to_csv(output_dir / "analysis_key_unblinded.csv", index=False)

    _write_blinded_workbook(
        packet_df=packet_df,
        cluster_df=cluster_df,
        output_xlsx=output_dir / "crc_wsi_pathology_review_packet_blinded.xlsx",
    )
    _make_contact_sheet(packet_df, output_dir / "blinded_patch_contact_sheet.png")

    readme = output_dir / "README_pathology_review_packet.md"
    readme.write_text(
        "\n".join(
            [
                "# CRC WSI Pathology Review Packet",
                "",
                "This folder contains a blinded review workbook for model-derived WSI patch clusters.",
                "",
                "Files:",
                "- `crc_wsi_pathology_review_packet_blinded.xlsx`: workbook for reviewer annotation.",
                "- `blinded_patch_manifest.csv`: blinded patch IDs and relative image paths.",
                "- `patch_images/`: copied patch PNG files with anonymized names.",
                "- `blinded_patch_contact_sheet.png`: quick visual overview for orientation.",
                "- `analysis_key_unblinded.csv`: internal linkage key; do not send to blinded reviewers.",
                "",
                "Reviewer-facing materials should exclude `analysis_key_unblinded.csv`.",
            ]
        ),
        encoding="utf-8",
    )

    print(f"Created blinded pathology review packet: {args.output_dir}")
    print(f"Patches: {len(packet_df)}")
    print(f"Clusters: {packet_df['cluster'].nunique()}")


if __name__ == "__main__":
    main()

