#!/usr/bin/env python3
"""
Script 4 - Build one annotated AnnData: QC-filtered cells (Script 2) + HNOCA labels and embeddings from ArchMap.

Input : output/02_qc/qc_filtered.h5ad, output/archmap/archmap_results.h5ad
Output: output/04_annotated/annotated.h5ad   raw counts in .X and layers['counts'];
        obs HNOCA_* (6 levels, uncertainty > 0.5 = NaN) + other ArchMap columns (prefix archmap_);
        obsm X_pca / X_umap (Script 2) + ArchMap embeddings (prefix archmap_)
This file is the input of Scripts 5-7 and is not modified downstream.
Run from the project root:  python scripts/Script_4_BuildAnnotatedH5ad.py
"""
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

QC_H5AD      = "output/02_qc/qc_filtered.h5ad"
ARCHMAP_H5AD = "output/archmap/archmap_results.h5ad"
OUT_H5AD     = "output/04_annotated/annotated.h5ad"

LABEL_MAP = {
    "annot_level_1_prediction_knn_filtered_by_uncert>0.5":      "HNOCA_cell_type",
    "annot_level_2_prediction_knn_filtered_by_uncert>0.5":      "HNOCA_cell_type_forebrain",
    "annot_level_3_rev2_prediction_knn_filtered_by_uncert>0.5": "HNOCA_cell_type_regions",
    "annot_level_4_rev2_prediction_knn_filtered_by_uncert>0.5": "HNOCA_cell_type_detail",
    "annot_region_rev2_prediction_knn_filtered_by_uncert>0.5":  "HNOCA_region",
    "annot_ntt_rev2_prediction_knn_filtered_by_uncert>0.5":     "HNOCA_NT",
}

qc = ad.read_h5ad(QC_H5AD)
X = sp.csr_matrix(qc.X)
out = ad.AnnData(X=X.copy(), obs=qc.obs.copy(), var=qc.var.copy())
out.layers["counts"] = X.copy()
for k, v in qc.obsm.items():
    out.obsm[k] = np.asarray(v)

# ArchMap output (query + reference cells): read obs/obsm only, match by barcode
am = ad.read_h5ad(ARCHMAP_H5AD, backed="r")
pos = am.obs_names.get_indexer(out.obs_names)
assert (pos >= 0).all(), "barcodes missing from the ArchMap output"

for src, dst in LABEL_MAP.items():
    out.obs[dst] = pd.Categorical(am.obs[src].astype(object).values[pos])
for c in am.obs.columns:
    if c.startswith("annot_") and c not in LABEL_MAP:
        v = am.obs[c].values[pos]
        out.obs[f"archmap_{c}"] = v if pd.api.types.is_numeric_dtype(am.obs[c]) else pd.Categorical(v.astype(object))
for k in am.obsm.keys():
    out.obsm[f"archmap_{k}"] = np.asarray(am.obsm[k])[pos].astype(np.float32)
am.file.close()

os.makedirs(os.path.dirname(OUT_H5AD), exist_ok=True)
out.write_h5ad(OUT_H5AD, compression="gzip")
print(f"Wrote {OUT_H5AD}: {out.n_obs:,} cells x {out.n_vars:,} genes")
