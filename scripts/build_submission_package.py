"""Build the Word-based JBI submission package.

The script copies current manuscript assets into a clean package directory,
converts key Markdown documents to DOCX, compiles CSV tables and figure panels
into Word files, and creates a zip archive beside the package folder.
"""
from __future__ import annotations

import csv
import re
import shutil
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = PROJECT_ROOT / "manuscript"
TABLES = MANUSCRIPT / "tables"
FIGURES = MANUSCRIPT / "figures"
PACKAGE = MANUSCRIPT / "submission_package_20260427"
ZIP_PATH = MANUSCRIPT / "submission_package_20260427.zip"

DOCUMENTS = [
    ("Main_Manuscript_Draft", MANUSCRIPT / "main_manuscript_polished_submission_draft_en.md"),
    ("Supplementary_Methods_Results", MANUSCRIPT / "supplementary_methods_results_draft_en.md"),
    ("Figure_Table_Legends", MANUSCRIPT / "figure_table_legends_en.md"),
    ("Cover_Letter_and_Highlights", MANUSCRIPT / "cover_letter_highlights_draft_20260427.md"),
    ("Submission_Readiness_Checklist", MANUSCRIPT / "submission_readiness_checklist_20260427.md"),
    ("JBI_Revision_Action_Log", MANUSCRIPT / "jbi_revision_action_log_20260427.md"),
    ("Submission_Consistency_Audit", MANUSCRIPT / "submission_consistency_audit_20260428.md"),
]


def _safe_reset_package() -> None:
    package = PACKAGE.resolve()
    manuscript = MANUSCRIPT.resolve()
    if package.parent != manuscript or not package.name.startswith("submission_package_"):
        raise RuntimeError(f"Refusing to reset unexpected package path: {package}")
    if package.exists():
        shutil.rmtree(package)
    (PACKAGE / "documents").mkdir(parents=True)
    (PACKAGE / "tables").mkdir(parents=True)
    (PACKAGE / "figures").mkdir(parents=True)


def _set_document_style(doc: Document) -> None:
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    style.paragraph_format.line_spacing = 1.15
    style.paragraph_format.space_after = Pt(6)
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
    for name, size, bold in [
        ("Title", 16, True),
        ("Heading 1", 14, True),
        ("Heading 2", 12, True),
        ("Heading 3", 11, True),
        ("Heading 4", 11, True),
    ]:
        if name in doc.styles:
            doc.styles[name].font.name = "Times New Roman"
            doc.styles[name].font.size = Pt(size)
            doc.styles[name].font.bold = bold
            doc.styles[name].paragraph_format.space_before = Pt(10 if name != "Title" else 0)
            doc.styles[name].paragraph_format.space_after = Pt(6)
    for name in ["List Bullet", "List Number"]:
        if name in doc.styles:
            doc.styles[name].font.name = "Times New Roman"
            doc.styles[name].font.size = Pt(11)
            doc.styles[name].paragraph_format.space_after = Pt(3)


def _clean_inline_markdown(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text


def _set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _set_cell_margins(cell, margin_twips: int = 60) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m in ["top", "start", "bottom", "end"]:
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(margin_twips))
        node.set(qn("w:type"), "dxa")


def _format_table(table, font_size: int = 8) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for r, row in enumerate(table.rows):
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            _set_cell_margins(cell)
            if r == 0:
                _set_cell_shading(cell, "D9EAF7")
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(0)
                for run in para.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(font_size)
                    if r == 0:
                        run.font.bold = True


def _add_display_equation(doc: Document, lines: list[str]) -> None:
    equation = " ".join(line.strip() for line in lines if line.strip())
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_before = Pt(6)
    para.paragraph_format.space_after = Pt(6)
    run = para.add_run(equation)
    run.font.name = "Cambria Math"
    run.font.size = Pt(10)


def markdown_to_docx(source: Path, target: Path) -> None:
    doc = Document()
    _set_document_style(doc)
    in_code = False
    in_equation = False
    equation_lines: list[str] = []
    lines = source.read_text(encoding="utf-8").splitlines()
    for raw_line in lines:
        line = raw_line.rstrip()
        if line.strip() == r"\[":
            in_equation = True
            equation_lines = []
            continue
        if line.strip() == r"\]" and in_equation:
            _add_display_equation(doc, equation_lines)
            in_equation = False
            equation_lines = []
            continue
        if in_equation:
            equation_lines.append(line)
            continue
        if line.startswith("```"):
            in_code = not in_code
            continue
        if not line:
            continue
        if in_code:
            para = doc.add_paragraph(line)
            para.style = doc.styles["No Spacing"]
            continue
        if line.startswith("#"):
            hashes = len(line) - len(line.lstrip("#"))
            heading = _clean_inline_markdown(line.lstrip("#").strip())
            if hashes == 1:
                para = doc.add_paragraph(heading, style="Title")
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                doc.add_heading(heading, level=min(max(hashes - 1, 1), 4))
        elif line.startswith("- "):
            doc.add_paragraph(_clean_inline_markdown(line[2:]), style="List Bullet")
        elif re.match(r"^\d+\. ", line):
            doc.add_paragraph(_clean_inline_markdown(re.sub(r"^\d+\. ", "", line)), style="List Number")
        elif line.startswith("|") and line.endswith("|"):
            # Keep markdown tables readable without trying to infer complex spans.
            doc.add_paragraph(_clean_inline_markdown(line))
        else:
            doc.add_paragraph(_clean_inline_markdown(line))
    doc.save(target)


def compile_tables(target: Path) -> None:
    doc = Document()
    _set_document_style(doc)
    title = doc.add_paragraph("Compiled Manuscript Tables", style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for csv_path in sorted(TABLES.glob("*.csv")):
        doc.add_heading(csv_path.name, level=1)
        rows = []
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle)
            for i, row in enumerate(reader):
                rows.append(row)
                if i >= 40:
                    break
        if not rows:
            doc.add_paragraph("Empty table.")
            continue
        n_cols = max(len(row) for row in rows)
        table = doc.add_table(rows=len(rows), cols=n_cols)
        for r, row in enumerate(rows):
            for c in range(n_cols):
                table.cell(r, c).text = row[c] if c < len(row) else ""
        _format_table(table, font_size=7)
        if len(rows) == 41:
            doc.add_paragraph("Note: table preview truncated to first 40 data rows; full CSV is included in the package.")
        doc.add_section(WD_SECTION.NEW_PAGE)
    doc.save(target)


def compile_figures(target: Path) -> None:
    doc = Document()
    _set_document_style(doc)
    title = doc.add_paragraph("Compiled Manuscript Figures", style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for fig_path in sorted(FIGURES.glob("*")):
        if fig_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        doc.add_heading(fig_path.name, level=1)
        try:
            doc.add_picture(str(fig_path), width=Inches(6.2))
        except Exception as exc:  # pragma: no cover - defensive package generation
            doc.add_paragraph(f"Could not embed figure: {exc}")
        doc.add_section(WD_SECTION.NEW_PAGE)
    doc.save(target)


def copy_assets() -> None:
    for name, source in DOCUMENTS:
        if not source.exists():
            continue
        shutil.copy2(source, PACKAGE / "documents" / source.name)
        markdown_to_docx(source, PACKAGE / "documents" / f"{name}.docx")
    compile_tables(PACKAGE / "documents" / "Tables_Compiled.docx")
    compile_figures(PACKAGE / "documents" / "Figures_Compiled.docx")
    for path in sorted(TABLES.glob("*")):
        if path.is_file():
            shutil.copy2(path, PACKAGE / "tables" / path.name)
    for path in sorted(FIGURES.glob("*")):
        if path.is_file():
            shutil.copy2(path, PACKAGE / "figures" / path.name)


def write_readme() -> None:
    readme = PACKAGE / "documents" / "README_submission_package.md"
    readme.write_text(
        "\n".join(
            [
                "# JBI Submission Package",
                "",
                "This folder contains the current manuscript draft, supplementary methods/results, legends, cover letter/highlights, submission checklist, revision action log, consistency audit, compiled tables, compiled figures, and source CSV/figure assets.",
                "",
                "Submission-facing files are the main manuscript, supplementary methods/results, figure/table legends, cover letter/highlights, tables, and figures. Older planning drafts outside this package are archival and should not be used for submission.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    markdown_to_docx(readme, PACKAGE / "documents" / "README_submission_package.docx")


def make_zip() -> None:
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(PACKAGE.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(PACKAGE.parent))


def main() -> None:
    _safe_reset_package()
    copy_assets()
    write_readme()
    make_zip()
    docx_count = len(list((PACKAGE / "documents").glob("*.docx")))
    table_count = len(list((PACKAGE / "tables").glob("*")))
    figure_count = len(list((PACKAGE / "figures").glob("*")))
    print(f"Package: {PACKAGE}")
    print(f"Zip: {ZIP_PATH}")
    print(f"DOCX files: {docx_count}; tables: {table_count}; figures: {figure_count}")


if __name__ == "__main__":
    main()

