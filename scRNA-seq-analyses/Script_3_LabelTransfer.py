#!/usr/bin/env python3
"""
Script 3 - Transfer HNOCA labels from the ArchMap result onto the QC-filtered cells; marker genes per
Leiden cluster; cell-type composition per sample.

Input : output/02_qc/qc_filtered.h5ad             (Script 2)
        output/archmap/archmap_results.h5ad        (ArchMap mapping of the Script 2 file onto HNOCA)
        scripts/custom_markers.txt                 (marker panel)
Output: output/03_label_transfer/  marker_genes.csv, MarkerGenes_Dotplot, Composition_<level>_by_sample,
        UMAP_<level>
Run from the project root:  python scripts/Script_3_LabelTransfer.py
"""
import os
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

QC_H5AD      = "output/02_qc/qc_filtered.h5ad"
ARCHMAP_H5AD = "output/archmap/archmap_results.h5ad"
MARKERS      = "scripts/custom_markers.txt"
OUT_DIR      = "output/03_label_transfer"
CLUSTER_COL  = "leiden_0.5"
MIN_EXPR_FRAC = 0.25     # marker must be detected in >= 25 % of the cluster's cells
N_TOP_DOTPLOT = 5
N_TOP_TABLE   = 50

# ArchMap kNN predictions with uncertainty > 0.5 set to NaN -> clean column names
LABEL_MAP = {
    "annot_level_1_prediction_knn_filtered_by_uncert>0.5":      "HNOCA_cell_type",
    "annot_level_2_prediction_knn_filtered_by_uncert>0.5":      "HNOCA_cell_type_forebrain",
    "annot_level_3_rev2_prediction_knn_filtered_by_uncert>0.5": "HNOCA_cell_type_regions",
    "annot_level_4_rev2_prediction_knn_filtered_by_uncert>0.5": "HNOCA_cell_type_detail",
    "annot_region_rev2_prediction_knn_filtered_by_uncert>0.5":  "HNOCA_region",
    "annot_ntt_rev2_prediction_knn_filtered_by_uncert>0.5":     "HNOCA_NT",
}

os.makedirs(OUT_DIR, exist_ok=True)
qc = sc.read_h5ad(QC_H5AD)
am = sc.read_h5ad(ARCHMAP_H5AD, backed="r")

# ---- label transfer (by cell barcode) -----------------------------------------
assert qc.obs_names.isin(am.obs_names).all(), "barcodes missing from the ArchMap output"
for src, dst in LABEL_MAP.items():
    qc.obs[dst] = am.obs[src].reindex(qc.obs_names).values
    print(f"{dst:<28} {qc.obs[dst].notna().sum():,} / {qc.n_obs:,} cells labelled")

# ---- marker genes per cluster (one vs rest) ------------------------------------
norm = qc.copy()
sc.pp.normalize_total(norm, target_sum=1e4)
sc.pp.log1p(norm)
norm.obs["cluster"] = norm.obs[CLUSTER_COL].astype(str)
sc.tl.rank_genes_groups(norm, groupby="cluster", method="t-test_overestim_var", pts=True)

clusters = sorted(norm.obs["cluster"].unique(), key=int)
tables, top = [], []
for cl in clusters:
    df = sc.get.rank_genes_groups_df(norm, group=cl)
    df = df[df["pct_nz_group"] >= MIN_EXPR_FRAC].sort_values("logfoldchanges", ascending=False)
    tables.append(df.head(N_TOP_TABLE).assign(cluster=cl))
    top += [g for g in df["names"].head(N_TOP_DOTPLOT) if g not in top]
pd.concat(tables).to_csv(os.path.join(OUT_DIR, "marker_genes.csv"), index=False)

panel = [l.strip() for l in open(MARKERS) if l.strip() and not l.startswith("#")]
panel = list(dict.fromkeys(g for g in panel if g in norm.var_names))
norm.obs["cluster"] = pd.Categorical(norm.obs["cluster"], categories=clusters, ordered=True)
fig, axes = plt.subplots(2, 1, figsize=(max(10, 0.8 * len(clusters)), 9))
sc.pl.dotplot(norm, top, groupby="cluster", standard_scale="var", ax=axes[0], show=False,
              title="Top markers per cluster")
sc.pl.dotplot(norm, panel, groupby="cluster", standard_scale="var", ax=axes[1], show=False,
              title="Marker panel")
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT_DIR, f"MarkerGenes_Dotplot.{ext}"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ---- composition per sample and UMAP per annotation level ------------------------
samples = sorted(qc.obs["batch"].astype(str).unique())
xy = np.asarray(qc.obsm["X_umap"])
for col in [CLUSTER_COL] + list(LABEL_MAP.values()):
    lab = qc.obs[col].astype(object).where(qc.obs[col].notna(), "unassigned").astype(str)
    tab = pd.crosstab(lab, qc.obs["batch"].astype(str))[samples]
    frac = tab / tab.sum()
    pd.concat({"n_cells": tab, "fraction": frac}, axis=1).to_csv(
        os.path.join(OUT_DIR, f"Composition_{col}_by_sample.csv"))

    order = [o for o in frac.mean(axis=1).sort_values(ascending=False).index if o != "unassigned"]
    order += ["unassigned"] if "unassigned" in frac.index else []
    colors = {c: plt.cm.tab20(i % 20) for i, c in enumerate(sorted(o for o in order if o != "unassigned"))}
    colors["unassigned"] = "#BDBDBD"

    fig, ax = plt.subplots(figsize=(1.6 * len(samples) + 4, 6))
    bottom = np.zeros(len(samples))
    for c in order:
        ax.bar(range(len(samples)), frac.loc[c], bottom=bottom, color=colors[c], label=c,
               edgecolor="white", linewidth=0.4)
        bottom += frac.loc[c].values
    ax.set_xticks(range(len(samples)))
    ax.set_xticklabels([f"{s}\n(n={tab[s].sum():,})" for s in samples])
    ax.set_ylabel("Fraction of cells")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7, frameon=False)
    fig.savefig(os.path.join(OUT_DIR, f"Composition_{col}_by_sample.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7))
    un = (lab == "unassigned").values
    for m in (un, ~un):                       # unassigned cells drawn underneath
        ax.scatter(xy[m, 0], xy[m, 1], c=[colors[c] for c in lab[m]], s=1, linewidths=0, rasterized=True)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=colors[c], label=c) for c in order],
              bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7, frameon=False)
    ax.set_axis_off()
    fig.savefig(os.path.join(OUT_DIR, f"UMAP_{col}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
