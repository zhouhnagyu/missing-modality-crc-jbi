import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const projectRoot = process.cwd();
const summaryCsv = path.join(projectRoot, "manuscript", "tables", "table_wsi_patch_clusters.csv");
const examplesCsv = path.join(projectRoot, "manuscript", "figures", "wsi_patch_cluster_examples", "export_manifest.csv");
const outputDir = path.join(projectRoot, "outputs", "pathology_review_20260424");
const outputXlsx = path.join(outputDir, "crc_wsi_pathology_review_packet.xlsx");
const previewDir = path.join(outputDir, "previews");

function parseCsv(text) {
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    const next = text[i + 1];
    if (inQuotes) {
      if (ch === '"' && next === '"') {
        cell += '"';
        i += 1;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\n") {
      row.push(cell.replace(/\r$/, ""));
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell.replace(/\r$/, ""));
    rows.push(row);
  }
  const [header, ...body] = rows.filter((r) => !(r.length === 1 && r[0] === ""));
  return body.map((r) => Object.fromEntries(header.map((h, idx) => [h, r[idx] ?? ""])));
}

function num(v, digits = 4) {
  const n = Number(v);
  return Number.isFinite(n) ? Number(n.toFixed(digits)) : "";
}

function sci(v) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toExponential(2) : "";
}

function fileUri(p) {
  return `file:///${String(p).replace(/\\/g, "/")}`;
}

async function readCsv(filePath) {
  const text = await fs.readFile(filePath, "utf8");
  return parseCsv(text);
}

function setHeader(range, fill = "#1F4E79") {
  range.format = {
    fill,
    font: { bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    wrapText: true,
  };
}

async function main() {
  await fs.mkdir(outputDir, { recursive: true });
  await fs.mkdir(previewDir, { recursive: true });

  const summaryRows = await readCsv(summaryCsv);
  const exampleRows = (await readCsv(examplesCsv)).filter((r) => r.status === "ok");

  const workbook = Workbook.create();
  const overview = workbook.worksheets.add("Overview");
  const clusters = workbook.worksheets.add("ClusterSummary");
  const review = workbook.worksheets.add("PatchReview");
  const codebook = workbook.worksheets.add("Codebook");

  overview.showGridLines = false;
  clusters.showGridLines = false;
  review.showGridLines = false;
  codebook.showGridLines = false;

  overview.getRange("A1:J2").merge();
  overview.getRange("A1").values = [["CRC WSI Patch Pathology Review Packet"]];
  overview.getRange("A1").format = {
    fill: "#173F5F",
    font: { bold: true, color: "#FFFFFF", size: 16 },
    horizontalAlignment: "center",
    verticalAlignment: "center",
  };

  overview.getRange("A4:B11").values = [
    ["Review purpose", "Blind pathology review of model-derived latent WSI patch clusters"],
    ["Source cohort", "TCGA-COAD/READ, 5-fold out-of-fold predictions"],
    ["Patch pool", "21,978 top-attention patches from 625 TCGA patients"],
    ["Clustering", "PCA + k-means, 6 latent patch phenotypes"],
    ["High-risk enriched clusters", "Cluster 1 and Cluster 2"],
    ["Primary caution", "Clusters are embedding-defined patterns, not validated histologic labels"],
    ["Main figure", "figure_10_wsi_patch_cluster_exemplars.png"],
    ["Workbook created", "2026-04-24"],
  ];
  setHeader(overview.getRange("A4:A11"), "#2F5D50");
  overview.getRange("A4:B11").format.wrapText = true;
  overview.getRange("A4:B11").format.columnWidthPx = 220;
  overview.getRange("B4:B11").format.columnWidthPx = 540;

  overview.getRange("D4:H4").merge();
  overview.getRange("D4").values = [["Suggested review workflow"]];
  overview.getRange("D4").format = {
    fill: "#8C4F2B",
    font: { bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center",
    verticalAlignment: "center",
  };
  overview.getRange("D5:H10").values = [
    ["1", "Open Figure 10 and the PatchReview sheet", "", "", ""],
    ["2", "Review each exemplar patch without reading cluster enrichment first", "", "", ""],
    ["3", "Fill Primary interpretation, Tissue compartment, and binary feature fields", "", "", ""],
    ["4", "Use Confidence and Review status to flag uncertain or low-quality patches", "", "", ""],
    ["5", "After all rows are completed, compare whether enriched clusters share a recognizable morphology", "", "", ""],
    ["6", "Keep histologic naming conservative unless multiple reviewers agree", "", "", ""],
  ];
  overview.getRange("D5:D10").format = {
    fill: "#F4E3D7",
    font: { bold: true, color: "#7A3516" },
    horizontalAlignment: "center",
  };
  for (let row = 5; row <= 10; row += 1) {
    overview.getRange(`E${row}:H${row}`).merge();
  }
  overview.getRange("E5:H10").format.wrapText = true;
  overview.getRange("D5:D10").format.columnWidthPx = 52;
  overview.getRange("E:H").format.columnWidthPx = 160;
  overview.getRange("D5:H10").format.rowHeightPx = 38;

  overview.getRange("A14:H14").merge();
  overview.getRange("A14").values = [[
    "Interpretation rule: treat every cluster as a model-derived latent phenotype first. Only upgrade to a histologic label after pathology review supports it."
  ]];
  overview.getRange("A14").format = {
    fill: "#FFF2CC",
    font: { bold: true, color: "#7F6000" },
    wrapText: true,
  };
  overview.getRange("A14:H15").merge();
  overview.getRange("A4:H15").format.rowHeightPx = 28;

  const clusterHeader = [[
    "Cluster", "Patches", "Unique samples", "Mean attention", "Median attention",
    "Mean rank", "Mean risk", "High-risk count", "Low-risk count",
    "High-risk proportion", "Low-risk proportion", "log2 enrichment",
    "Odds ratio", "Fisher p", "FDR"
  ]];
  clusters.getRange("A1:O1").values = clusterHeader;
  setHeader(clusters.getRange("A1:O1"));
  clusters.getRange(`A2:O${summaryRows.length + 1}`).values = summaryRows.map((r) => [
    Number(r.cluster),
    Number(r.n_patches),
    Number(r.n_unique_samples),
    num(r.mean_attention_weight, 6),
    num(r.median_attention_weight, 6),
    num(r.mean_attention_rank_within_slide, 2),
    num(r.mean_risk, 3),
    Number(r.high_risk_count),
    Number(r.low_risk_count),
    num(r.high_risk_proportion, 3),
    num(r.low_risk_proportion, 3),
    num(r.log2_high_vs_low_enrichment, 3),
    num(r.odds_ratio_high_vs_low, 3),
    sci(r.fisher_p),
    sci(r.fdr_bh),
  ]);
  clusters.freezePanes.freezeRows(1);
  clusters.getRange("A:O").format.columnWidthPx = 105;
  clusters.getRange("B:C").format.columnWidthPx = 95;
  clusters.getRange("L:O").format.columnWidthPx = 110;
  clusters.getRange("A1:O7").format.wrapText = true;
  clusters.getRange("Q1:R1").values = [["Cluster", "log2 enrichment"]];
  clusters.getRange("Q2:R7").values = summaryRows.map((r) => [`Cluster ${r.cluster}`, Number(r.log2_high_vs_low_enrichment)]);
  setHeader(clusters.getRange("Q1:R1"), "#5B9BD5");
  const chart = clusters.charts.add("bar", clusters.getRange("Q1:R7"));
  chart.title = "High-risk enrichment by latent patch cluster";
  chart.setPosition("Q9", "X25");
  chart.hasLegend = false;
  chart.xAxis = { axisType: "textAxis" };

  const codebookSections = [
    ["Field", "Allowed values"],
    ["Primary interpretation", "Tumor gland / Solid tumor / Mucin / Necrosis / Stroma / Inflammation / Vessel / Artifact / Normal / Unclear"],
    ["Tissue compartment", "Tumor epithelium / Stroma / Mixed / Acellular / Artifact / Unclear"],
    ["Binary fields", "Yes / No / Unclear"],
    ["Confidence", "High / Medium / Low"],
    ["Review status", "Not reviewed / Reviewed / Needs consensus / Exclude"],
    ["Reviewer", "Initials or name"],
  ];
  codebook.getRange("A1:B7").values = codebookSections;
  setHeader(codebook.getRange("A1:B1"), "#4B6A88");
  codebook.getRange("A:B").format.columnWidthPx = 220;
  codebook.getRange("B:B").format.columnWidthPx = 420;

  codebook.getRange("D1:D10").values = [["Primary interpretation"], ["Tumor gland"], ["Solid tumor"], ["Mucin"], ["Necrosis"], ["Stroma"], ["Inflammation"], ["Vessel"], ["Artifact"], ["Unclear"]];
  codebook.getRange("E1:E6").values = [["Tissue compartment"], ["Tumor epithelium"], ["Stroma"], ["Mixed"], ["Acellular"], ["Artifact"]];
  codebook.getRange("F1:F4").values = [["Binary"], ["Yes"], ["No"], ["Unclear"]];
  codebook.getRange("G1:G4").values = [["Confidence"], ["High"], ["Medium"], ["Low"]];
  codebook.getRange("H1:H5").values = [["Review status"], ["Not reviewed"], ["Reviewed"], ["Needs consensus"], ["Exclude"]];
  setHeader(codebook.getRange("D1:H1"), "#4B6A88");

  const reviewHeader = [[
    "Cluster", "Sample ID", "Risk group", "Risk", "Attention",
    "Patch index", "X", "Y", "Patch image path", "Raw slide path",
    "Primary interpretation", "Tissue compartment", "Tumor present",
    "Necrosis", "Mucin", "Inflammation", "Artifact", "Confidence",
    "Review status", "Reviewer", "Comments"
  ]];
  const reviewData = exampleRows.map((r) => [
    Number(r.cluster),
    r.sample_id,
    r.risk_group,
    num(r.risk, 3),
    num(r.attention_weight, 6),
    Number(r.patch_index),
    Number(r.coord_x),
    Number(r.coord_y),
    r.export_path,
    r.raw_slide_path,
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "Not reviewed",
    "",
    "",
  ]);
  review.getRange(`A1:U${reviewData.length + 1}`).values = [reviewHeader[0], ...reviewData];
  setHeader(review.getRange("A1:U1"), "#7B4F80");
  review.freezePanes.freezeRows(1);
  review.freezePanes.freezeColumns(2);
  review.getRange("A:U").format.wrapText = true;
  review.getRange("A:A").format.columnWidthPx = 70;
  review.getRange("B:C").format.columnWidthPx = 95;
  review.getRange("D:E").format.columnWidthPx = 80;
  review.getRange("F:H").format.columnWidthPx = 70;
  review.getRange("I:J").format.columnWidthPx = 330;
  review.getRange("K:U").format.columnWidthPx = 120;
  review.getRange(`K2:K${reviewData.length + 1}`).dataValidation = {
    rule: { type: "list", values: ["Tumor gland", "Solid tumor", "Mucin", "Necrosis", "Stroma", "Inflammation", "Vessel", "Artifact", "Unclear"] },
  };
  review.getRange(`L2:L${reviewData.length + 1}`).dataValidation = {
    rule: { type: "list", values: ["Tumor epithelium", "Stroma", "Mixed", "Acellular", "Artifact", "Unclear"] },
  };
  for (const col of ["M", "N", "O", "P", "Q"]) {
    review.getRange(`${col}2:${col}${reviewData.length + 1}`).dataValidation = {
      rule: { type: "list", values: ["Yes", "No", "Unclear"] },
    };
  }
  review.getRange(`R2:R${reviewData.length + 1}`).dataValidation = {
    rule: { type: "list", values: ["High", "Medium", "Low"] },
  };
  review.getRange(`S2:S${reviewData.length + 1}`).dataValidation = {
    rule: { type: "list", values: ["Not reviewed", "Reviewed", "Needs consensus", "Exclude"] },
  };
  review.getRange(`C2:C${reviewData.length + 1}`).conditionalFormats.addCustom('=C2="High risk"', {
    fill: "#FDE9D9",
    font: { color: "#9C0006", bold: true },
  });
  review.getRange(`S2:S${reviewData.length + 1}`).conditionalFormats.addCustom('=S2="Reviewed"', {
    fill: "#E2F0D9",
    font: { color: "#215E21", bold: true },
  });
  review.getRange(`S2:S${reviewData.length + 1}`).conditionalFormats.addCustom('=S2="Needs consensus"', {
    fill: "#FFF2CC",
    font: { color: "#7F6000", bold: true },
  });

  const reviewTitle = review.getRange("W1:Z4");
  reviewTitle.merge();
  reviewTitle.values = [[
    "Review tip: stay blinded to cluster-level enrichment when making the first-pass call. Use the image path to open the cropped exemplar, then annotate morphology here."
  ]];
  reviewTitle.format = {
    fill: "#FFF2CC",
    font: { bold: true, color: "#7F6000" },
    wrapText: true,
    horizontalAlignment: "center",
    verticalAlignment: "center",
  };

  const reviewSummaryRange = review.getRange("W6:X10");
  reviewSummaryRange.values = [
    ["Total exemplars", exampleRows.length],
    ["Clusters represented", new Set(exampleRows.map((r) => r.cluster)).size],
    ["High-risk exemplars", exampleRows.filter((r) => r.risk_group === "High risk").length],
    ["Low-risk exemplars", exampleRows.filter((r) => r.risk_group === "Low risk").length],
    ["Default status", "Not reviewed"],
  ];
  setHeader(review.getRange("W6:W10"), "#5B9BD5");

  const inspect1 = await workbook.inspect({
    kind: "table",
    range: "Overview!A1:H15",
    include: "values,formulas",
    tableMaxRows: 20,
    tableMaxCols: 12,
  });
  const inspect2 = await workbook.inspect({
    kind: "table",
    range: `PatchReview!A1:U${Math.min(8, reviewData.length + 1)}`,
    include: "values,formulas",
    tableMaxRows: 10,
    tableMaxCols: 21,
  });
  const formulaScan = await workbook.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 100 },
    summary: "formula error scan",
  });

  await fs.writeFile(path.join(outputDir, "inspect_overview.ndjson"), inspect1.ndjson, "utf8");
  await fs.writeFile(path.join(outputDir, "inspect_patchreview.ndjson"), inspect2.ndjson, "utf8");
  await fs.writeFile(path.join(outputDir, "formula_scan.ndjson"), formulaScan.ndjson, "utf8");

  const renderTargets = [
    { sheetName: "Overview", file: "overview.png" },
    { sheetName: "ClusterSummary", file: "cluster_summary.png" },
    { sheetName: "PatchReview", file: "patch_review.png" },
    { sheetName: "Codebook", file: "codebook.png" },
  ];
  for (const target of renderTargets) {
    const blob = await workbook.render({
      sheetName: target.sheetName,
      autoCrop: "all",
      scale: 1,
      format: "png",
    });
    const bytes = new Uint8Array(await blob.arrayBuffer());
    await fs.writeFile(path.join(previewDir, target.file), bytes);
  }

  const exported = await SpreadsheetFile.exportXlsx(workbook);
  await exported.save(outputXlsx);
  console.log(outputXlsx);
}

await main();
