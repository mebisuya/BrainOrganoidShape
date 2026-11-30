# Analysis scripts — scRNA-seq of Shroom3 ON vs control cerebral organoids

Run all scripts from the project root, in this order. Paths are set at the top of each script.

| Step | Script | Output |
|---|---|---|
| 1 | `Rscript scripts/Script_1_ConvertToH5ad.R` | `output/01_h5ad/raw_counts.h5ad` |
| 2 | `python scripts/Script_2_QC_Clustering.py` | `output/02_qc/qc_filtered.h5ad` |
| — | Upload `qc_filtered.h5ad` to ArchMap (HNOCA reference, batch key `batch`); save the result as `output/archmap/archmap_results.h5ad` | |
| 3 | `python scripts/Script_3_LabelTransfer.py` | `output/03_label_transfer/` |
| 4 | `python scripts/Script_4_BuildAnnotatedH5ad.py` | `output/04_annotated/annotated.h5ad` |
| 6 | `python scripts/Script_6_ProgenitorSubtypes.py` | `output/06_progenitor_subtypes/subtype_calls.csv` |
| 7 | `python scripts/Script_7_FinalAnnotation.py` | `output/07_final_annotation/final_labels.csv`, `final_annotated.h5ad` |
| 5 | `python scripts/Script_5_MarkerDensity_CellCycle.py` | `output/05_markers_cellcycle/` (needs `final_labels.csv` from Script 7) |

`custom_markers.txt` is the marker panel used by Scripts 3, 5 and 6 (Script 6 uses its section numbers).

Input data (`data/`): the 10x Flex count matrix (`counts/matrix.mtx.gz`, `features.tsv.gz`, `barcodes.tsv.gz`),
per-cell metadata (`counts/cell_infos.tab.gz`) and the sequencing facility's Seurat metadata (`sc_seurat/dmeta.tab.gz`,
`sc_seurat/removed_cells.tab.gz`).

Software: R with Matrix, data.table, SingleCellExperiment, zellkonverter; Python ≥ 3.11 with scanpy ≥ 1.10,
anndata ≥ 0.10, numpy, scipy, pandas, matplotlib, scikit-learn, leidenalg, igraph.
