#!/usr/bin/env python3
"""
Script 2 - Quality control, doublet removal, PCA, Leiden clustering and UMAP.

Input : output/01_h5ad/raw_counts.h5ad   (Script 1)
Output: output/02_qc/qc_filtered.h5ad    raw counts in .X, obs leiden_*, obsm X_pca / X_umap.
        This file is the query uploaded to ArchMap (HNOCA reference, batch key = 'batch').
Run from the project root:  python scripts/Script_2_QC_Clustering.py
"""
import os
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IN_H5AD  = "output/01_h5ad/raw_counts.h5ad"
OUT_DIR  = "output/02_qc"
OUT_H5AD = os.path.join(OUT_DIR, "qc_filtered.h5ad")

MIN_GENES   = 100      # genes per cell
MT_PCT_MAX  = 7.5      # % mitochondrial counts (10x Flex: no ribosomal genes, MT % is low)
MAD_NMADS   = 5        # per-sample outlier filter
MIN_CELLS   = 3        # cells per gene
N_HVG       = 2000
N_PCS       = 50
RESOLUTIONS = [0.3, 0.5, 0.8, 1.0]
SEED        = 42

os.makedirs(OUT_DIR, exist_ok=True)
adata = sc.read_h5ad(IN_H5AD)

# ---- QC metrics -------------------------------------------------------------
adata.var["mt"] = adata.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], log1p=True, inplace=True)

sc.pl.violin(adata, ["n_genes_by_counts", "total_counts", "pct_counts_mt"],
             groupby="batch", rotation=45, multi_panel=True, show=False)
plt.savefig(os.path.join(OUT_DIR, "QC_violins_by_sample.png"), dpi=300, bbox_inches="tight")
plt.close("all")


def mad_outlier(x, nmads, upper_only=False):
    x = np.asarray(x, float)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    if mad == 0:
        return np.zeros_like(x, bool)
    return x > med + nmads * mad if upper_only else np.abs(x - med) > nmads * mad


# ---- cell filters: fixed thresholds + per-sample MAD outliers -----------------
remove = (adata.obs["n_genes_by_counts"] < MIN_GENES) | (adata.obs["pct_counts_mt"] > MT_PCT_MAX)
for _, idx in adata.obs.groupby("batch", observed=True).groups.items():
    o = adata.obs.loc[idx]
    remove.loc[idx] |= (mad_outlier(o["log1p_total_counts"], MAD_NMADS)
                        | mad_outlier(o["log1p_n_genes_by_counts"], MAD_NMADS)
                        | mad_outlier(o["pct_counts_mt"], MAD_NMADS, upper_only=True))
adata = adata[~remove.values].copy()
sc.pp.filter_genes(adata, min_cells=MIN_CELLS)

# ---- doublets: Scrublet per sample --------------------------------------------
sc.pp.scrublet(adata, batch_key="batch", n_prin_comps=15, random_state=SEED)
adata = adata[~adata.obs["predicted_doublet"].astype(bool).values].copy()
print(f"After QC and doublet removal: {adata.n_obs:,} cells x {adata.n_vars:,} genes")

# ---- normalisation, HVGs, PCA (no integration across samples) ------------------
counts = adata.X.copy()
adata.layers["counts"] = counts
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=N_HVG, flavor="seurat_v3",
                            batch_key="batch", layer="counts")
sc.pp.pca(adata, n_comps=N_PCS, mask_var="highly_variable", svd_solver="arpack", random_state=SEED)

# number of PCs from the elbow: min of (first PC with cumulative variance > 90 % and own variance < 5 %)
# and (last PC after which the drop in variance is > 0.1 %); 16 PCs in this dataset
var = adata.uns["pca"]["variance"]
pct = var / var.sum() * 100                     # % of the variance captured by the computed PCs
cum = np.cumsum(pct)
co1 = np.where((cum > 90) & (pct < 5))[0]
co1 = co1[0] + 1 if len(co1) else len(pct)
co2 = np.where(pct[:-1] - pct[1:] > 0.1)[0]
co2 = co2[-1] + 2 if len(co2) else len(pct)
n_pcs = int(min(co1, co2))
print(f"PCs used for the neighbour graph: {n_pcs}")

# ---- neighbours, Leiden, UMAP ---------------------------------------------------
sc.pp.neighbors(adata, n_pcs=n_pcs, random_state=SEED)
for res in RESOLUTIONS:
    key = f"leiden_{res:g}"
    sc.tl.leiden(adata, resolution=res, random_state=SEED, key_added=key)
    print(f"  {key}: {adata.obs[key].nunique()} clusters")
sc.tl.umap(adata, min_dist=0.3, random_state=SEED)

sc.pl.umap(adata, color=["batch", "leiden_0.5"], frameon=False, show=False)
plt.savefig(os.path.join(OUT_DIR, "UMAP_batch_leiden0.5.png"), dpi=300, bbox_inches="tight")
plt.close("all")

# ---- write raw counts back to .X for ArchMap upload -------------------------------
adata.X = counts
del adata.layers["counts"]
adata.uns.pop("log1p", None)
adata.write_h5ad(OUT_H5AD)
print(f"Wrote {OUT_H5AD}")
