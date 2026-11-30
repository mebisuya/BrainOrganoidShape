#!/usr/bin/env Rscript
# Script 1 - Convert the 10x Flex raw-count matrix and per-cell metadata to an AnnData file (.h5ad).
#
# Input : 10x MTX directory (matrix.mtx.gz, features.tsv.gz, barcodes.tsv.gz) + per-cell metadata tables
# Output: h5ad with raw integer counts in .X and the sample in obs$batch
# Run from the project root:  Rscript scripts/Script_1_ConvertToH5ad.R

suppressPackageStartupMessages({
  library(Matrix)
  library(data.table)
  library(SingleCellExperiment)
  library(zellkonverter)
})

# ---- paths ------------------------------------------------------------------
mtx_dir       <- "data/counts"
cell_meta     <- "data/counts/cell_infos.tab.gz"         # per-cell metadata (DAY, COND, SAMPLE, ...)
extra_meta    <- "data/sc_seurat/dmeta.tab.gz"           # Seurat clusters and cell-cycle scores
exclude_cells <- "data/sc_seurat/removed_cells.tab.gz"   # cells removed by the sequencing facility
out_h5ad      <- "output/01_h5ad/raw_counts.h5ad"

# ---- counts -----------------------------------------------------------------
counts   <- as(readMM(file.path(mtx_dir, "matrix.mtx.gz")), "CsparseMatrix")
features <- fread(file.path(mtx_dir, "features.tsv.gz"), header = FALSE)
barcodes <- fread(file.path(mtx_dir, "barcodes.tsv.gz"), header = FALSE)[[1]]
rownames(counts) <- make.unique(features[[2]])            # gene symbols
colnames(counts) <- barcodes
stopifnot(all(counts@x >= 0), all(counts@x == floor(counts@x)))   # raw integer counts

# ---- metadata ---------------------------------------------------------------
cm   <- as.data.frame(fread(cell_meta))
meta <- cm[match(barcodes, cm$CELLID), setdiff(colnames(cm), "CELLID")]
rownames(meta) <- barcodes

em <- as.data.frame(fread(extra_meta))
em <- em[match(barcodes, em$CELLID), ]
meta$facility_clusters <- as.character(em$seurat_clusters)
for (col in c("Phase", "S.Score", "G2M.Score")) meta[[col]] <- em[[col]]

meta$batch  <- meta$SAMPLE                                 # sample = batch key for all later steps
meta$SAMPLE <- NULL
plot_cols <- grep("_low_avg_high|_x_MERGED_FROM_SAMPLE$", colnames(meta), value = TRUE)
all_na    <- colnames(meta)[vapply(meta, function(v) all(is.na(v)), logical(1))]
meta <- meta[, setdiff(colnames(meta), c(plot_cols, all_na))]
meta[] <- lapply(meta, function(x) if (is.character(x)) factor(x) else x)

# ---- drop cells removed by the facility -------------------------------------
keep   <- !barcodes %in% fread(exclude_cells, header = TRUE)[[1]]
counts <- counts[, keep]
meta   <- meta[keep, ]

# ---- write ------------------------------------------------------------------
dir.create(dirname(out_h5ad), recursive = TRUE, showWarnings = FALSE)
sce <- SingleCellExperiment(assays = list(counts = counts), colData = meta)
rowData(sce)$gene_ids <- features[[1]]
writeH5AD(sce, file = out_h5ad, X_name = "counts")
cat(sprintf("Wrote %s: %d genes x %d cells\n", out_h5ad, nrow(sce), ncol(sce)))
