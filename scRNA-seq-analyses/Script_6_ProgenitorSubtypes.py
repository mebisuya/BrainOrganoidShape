#!/usr/bin/env python3
"""
Script 6 - Sub-annotation of progenitors (HNOCA level 1 = NPC, IP, Neuroepithelium, Glioblast) into
apical RG / outer RG / IP / NPC with gene-signature scores and cluster-level rules fixed in advance.

Input : output/04_annotated/annotated.h5ad   (Script 4)
        scripts/custom_markers.txt           (marker panel; section numbers are used below)
Output: output/06_progenitor_subtypes/
        subtype_calls.csv                     per cell: subset clusters, npc_subtype, scores
        cluster_rules_table_res<r>.csv        per cluster: signature statistics and the call
        Markers_used.csv, Signature_null_thresholds.csv, Resolution_stability.csv
        UMAP_npc_subtype.png, Dotplot_markers_res0.5.png
Run from the project root:  python scripts/Script_6_ProgenitorSubtypes.py
"""
import os
import re
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IN_H5AD  = "output/04_annotated/annotated.h5ad"
MARKERS  = "scripts/custom_markers.txt"
OUT_DIR  = "output/06_progenitor_subtypes"
SUBSET   = ["NPC", "IP", "Neuroepithelium", "Glioblast"]
L1, L2, L3 = "HNOCA_cell_type", "HNOCA_cell_type_forebrain", "HNOCA_cell_type_regions"
N_HVG, N_PCS, N_NEIGHBORS = 2000, 30, 15
RESOLUTIONS, CALL_RES = [0.3, 0.5, 0.8, 1.0], 0.5
N_NULL, NULL_Q = 200, 0.95
# cluster rules
MIN_FRAC_POS, MIN_FRAC_EOMES, MIN_ORG_GENES = 0.5, 0.3, 3
GENE_UP_DIFF, GENE_UP_FRAC = 0.25, 0.25     # "enriched" oRG gene: log1p mean difference vs rest, % expressing
SEED = 0

# Cell-cycle genes (Tirosh et al. 2016 lists as used in this analysis)
S_GENES = ["MCM5", "PCNA", "TYMS", "FEN1", "MCM2", "MCM4", "RRM1", "UNG", "GINS2", "MCM6", "CDCA7", "DTL",
           "PRIM1", "UHRF1", "CENPU", "HELLS", "RFC2", "RPA2", "NASP", "RAD51AP1", "GMNN", "WDR76", "SLBP",
           "CCNE2", "UBR7", "POLD3", "MSH2", "ATAD2", "RAD51", "RRM2", "CDC45", "CDC6", "EXO1", "TIPIN",
           "DSCC1", "BLM", "CASP8AP2", "USP1", "CLSPN", "POLA1", "CHAF1B", "BRIP1", "E2F8"]
G2M_GENES = ["HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A", "NDC80", "CKS2", "NUF2", "CKS1B",
             "MKI67", "TMPO", "CENPF", "TACC3", "PIMREG", "SMC4", "CCNB2", "CKAP2L", "CKAP2", "AURKB", "BUB1",
             "KIF11", "ANP32E", "TUBB4B", "GTSE1", "KIF20B", "HJURP", "CDCA3", "JPT1", "CDC20", "TTK",
             "CDC25C", "KIF2C", "RANGAP1", "NCAPD2", "DLGAP5", "CDCA2", "CDCA8", "ECT2", "KIF23", "HMMR",
             "AURKA", "PSRC1", "ANLN", "LBR", "CKAP5", "CENPE", "CTCF", "NEK2", "G2E3", "GAS2L3", "CBX5", "CENPA"]
ALIASES = {"CENPU": "MLF1IP", "PIMREG": "FAM64A", "JPT1": "HN1", "CCN2": "CTGF", "CCN1": "CYR61"}

# Signatures: marker-panel sections + published markers (gene order matters for the random null)
SIGNATURES = ["panRG", "aRG", "oRG", "IP", "NE"]
PANEL_SECTIONS = {"panRG": [2], "aRG": [3, 4], "oRG": [5], "IP": [6], "NE": [13]}
MOVE_TO = {"FABP7": "panRG"}                  # shared by apical and outer RG
ADDED_MARKERS = {
    "SLC1A3": ("panRG", "Pollen et al. 2015"), "FABP7": ("panRG", "Pollen et al. 2015"),
    "FBXO32": ("aRG", "Nowakowski et al. 2017; Polioudakis et al. 2019"),
    "CCN2": ("aRG", "Nowakowski et al. 2017"), "CCN1": ("aRG", "Nowakowski et al. 2017"),
    "PALLD": ("aRG", "Nowakowski et al. 2017"),
    "PTPRZ1": ("oRG", "Pollen et al. 2015"), "MOXD1": ("oRG", "Pollen et al. 2015; Nowakowski et al. 2017"),
    "CLU": ("oRG", "Pollen et al. 2015; Polioudakis et al. 2019"),
    "PPP1R17": ("IP", "Polioudakis et al. 2019; Nowakowski et al. 2017"),
    "NHLH1": ("IP", "Polioudakis et al. 2019"), "NEUROD4": ("IP", "Polioudakis et al. 2019"),
    "SSTR2": ("IP", "Polioudakis et al. 2019"),
}
SUBTYPE_COLORS = {"aRG": "#1f77b4", "oRG": "#d62728", "IP": "#2ca02c", "NPC": "#ff7f0e",
                  "Neuroepithelium": "#9467bd", "Glioblast": "#8c564b"}

os.makedirs(OUT_DIR, exist_ok=True)
out = lambda f: os.path.join(OUT_DIR, f)


def resolve(g, var):
    return g if g in var else (ALIASES.get(g) if ALIASES.get(g) in var else None)


class Scorer:
    """Signature score = mean expression of the genes - mean of expression-bin-matched control genes
    (Tirosh et al. 2016); null = scores of random gene sets matched gene-by-gene for expression bin."""
    def __init__(self, X, var_names, n_bins=25, ctrl_size=50, seed=0):
        self.X = X.tocsc() if sp.issparse(X) else np.asarray(X)
        self.var = pd.Index(var_names)
        ranks = pd.Series(np.asarray(self.X.mean(axis=0)).ravel()).rank(method="min")
        self.bins = pd.qcut(ranks, n_bins, labels=False, duplicates="drop").values
        self.bin_genes = {b: np.where(self.bins == b)[0] for b in np.unique(self.bins)}
        self.ctrl_size, self.rng = ctrl_size, np.random.default_rng(seed)

    def _mean(self, idx):
        return np.asarray(self.X[:, idx].mean(axis=1)).ravel()

    def score_idx(self, gidx):
        ctrl = [self.rng.choice(np.setdiff1d(self.bin_genes[b], gidx),
                                min(self.ctrl_size, len(np.setdiff1d(self.bin_genes[b], gidx))), replace=False)
                for b in np.unique(self.bins[gidx])]
        return self._mean(gidx) - self._mean(np.unique(np.concatenate(ctrl)))

    def score(self, genes):
        return self.score_idx(self.var.get_indexer(genes))

    def null_threshold(self, genes, n_null, q):
        gidx = self.var.get_indexer(genes)
        pooled = [self.score_idx(np.unique([self.rng.choice(self.bin_genes[self.bins[g]]) for g in gidx]))
                  for _ in range(n_null)]
        return float(np.quantile(np.concatenate(pooled), q))


# ---- 1. load and subset -------------------------------------------------------
full = sc.read_h5ad(IN_H5AD)
full.X = full.layers["counts"].copy()
l1 = full.obs[L1].astype(object).fillna("unassigned").astype(str)
mask = l1.isin(SUBSET).values
sub = full[mask].copy()
for c in (L1, L2, L3):
    sub.obs[c] = sub.obs[c].astype(object).fillna("unassigned").astype(str).values
print(f"Subset: {mask.sum():,} of {full.n_obs:,} cells")

# ---- 2. marker signatures -----------------------------------------------------
panel, sec = [], None
for line in open(MARKERS):
    s = line.strip()
    m = re.match(r"#\s*(\d+)\s", s)
    if m:
        sec = int(m.group(1))
    elif s and not s.startswith("#"):
        panel.append((sec, s.upper()))
recs = [(MOVE_TO.get(g, sig), g, f"marker panel section {n}")
        for sig, secs in PANEL_SECTIONS.items() for n, g in panel if n in secs]
recs += [(sig, g, src) for g, (sig, src) in ADDED_MARKERS.items() if (sig, g) not in {(r[0], r[1]) for r in recs}]
mk = pd.DataFrame(recs, columns=["signature", "gene", "source"]).drop_duplicates(["gene", "signature"])
mk["data_name"] = [resolve(g, sub.var_names) for g in mk["gene"]]
mk.to_csv(out("Markers_used.csv"), index=False)
sigs = {s: mk.loc[(mk.signature == s) & mk.data_name.notna(), "data_name"].tolist() for s in SIGNATURES}

# ---- 3. normalise, HVGs, cell-cycle scores (subset only) ----------------------------
sc.pp.normalize_total(sub, target_sum=1e4)
sc.pp.log1p(sub)
sub.layers["lognorm"] = sub.X.copy()
sc.pp.highly_variable_genes(sub, n_top_genes=N_HVG, batch_key="batch")     # Seurat method, log data
sc.tl.score_genes_cell_cycle(sub, s_genes=[resolve(g, sub.var_names) for g in S_GENES if resolve(g, sub.var_names)],
                             g2m_genes=[resolve(g, sub.var_names) for g in G2M_GENES if resolve(g, sub.var_names)],
                             random_state=SEED)
sub.obs = sub.obs.rename(columns={"phase": "phase_sub", "S_score": "S_score_sub", "G2M_score": "G2M_score_sub"})
sub.obs["cc_diff"] = sub.obs["S_score_sub"] - sub.obs["G2M_score_sub"]

# ---- 4. regress S - G2M, PCA, kNN, Leiden, UMAP (no integration) --------------------------
hv = sub[:, sub.var.highly_variable].copy()
sc.pp.regress_out(hv, ["cc_diff"])
sc.pp.scale(hv, max_value=10)
sc.tl.pca(hv, n_comps=N_PCS, random_state=SEED)
sub.obsm["X_pca_sub"] = hv.obsm["X_pca"]
del hv
sc.pp.neighbors(sub, n_neighbors=N_NEIGHBORS, use_rep="X_pca_sub", random_state=SEED)
for r in RESOLUTIONS:
    sc.tl.leiden(sub, resolution=r, key_added=f"leiden_sub_{r}", random_state=SEED,
                 flavor="igraph", n_iterations=2, directed=False)
sc.tl.umap(sub, random_state=SEED)

# ---- 5. signature scores; positive = above the 95th percentile of the null ----------------
scorer = Scorer(sub.layers["lognorm"], sub.var_names, seed=SEED)
thr = {}
for s in SIGNATURES:
    sub.obs[f"score_{s}"] = scorer.score(sigs[s])
    thr[s] = scorer.null_threshold(sigs[s], N_NULL, NULL_Q)
    sub.obs[f"pos_{s}"] = sub.obs[f"score_{s}"] > thr[s]
pd.DataFrame({"signature": list(thr), "null_p95": list(thr.values()),
              "genes": [",".join(sigs[s]) for s in thr]}).to_csv(out("Signature_null_thresholds.csv"), index=False)

# ---- 6. cluster-level calls ------------------------------------------------------
obs = sub.obs
z = {s: (obs[f"score_{s}"] - obs[f"score_{s}"].mean()) / obs[f"score_{s}"].std() for s in SIGNATURES}
genes = sorted({g for gl in sigs.values() for g in gl})
E = pd.DataFrame(sub.layers["lognorm"][:, sub.var_names.get_indexer(genes)].toarray(), index=obs.index, columns=genes)


def call(r):
    if r["frac_pos_IP"] >= MIN_FRAC_POS and r["frac_EOMES"] >= MIN_FRAC_EOMES:
        return "IP"
    rg = r["frac_pos_panRG"] >= MIN_FRAC_POS
    if (rg and r["frac_pos_oRG"] >= MIN_FRAC_POS and r["n_oRG_genes_up"] >= MIN_ORG_GENES
            and r["median_z_oRG"] > r["median_z_aRG"] and r["frac_HNOCA_Glioblast"] < 0.5):
        return "oRG"
    if rg and r["frac_pos_aRG"] >= MIN_FRAC_POS and r["median_z_aRG"] > r["median_z_oRG"]:
        return "aRG"
    return r["HNOCA_L1_majority"]                  # otherwise keep the majority HNOCA level-1 label


calls = {}
for res in RESOLUTIONS:
    col, rows = f"leiden_sub_{res}", []
    for cl in sorted(obs[col].unique(), key=int):
        m = (obs[col] == cl).values
        r = {"cluster": cl, "n_cells": int(m.sum())}
        for s in SIGNATURES:
            r[f"frac_pos_{s}"] = obs.loc[m, f"pos_{s}"].mean()
            r[f"median_z_{s}"] = z[s][m].median()
        up = [g for g in sigs["oRG"] if E.loc[m, g].mean() - E.loc[~m, g].mean() >= GENE_UP_DIFF
              and (E.loc[m, g] > 0).mean() >= GENE_UP_FRAC]
        r["n_oRG_genes_up"], r["oRG_genes_up"] = len(up), ",".join(up)
        r["frac_EOMES"] = (E.loc[m, "EOMES"] > 0).mean()
        r["HNOCA_L1_majority"] = obs.loc[m, L1].value_counts().index[0]
        r["frac_HNOCA_Glioblast"] = (obs.loc[m, L1] == "Glioblast").mean()
        r["call"] = call(r)
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.round(4).to_csv(out(f"cluster_rules_table_res{res}.csv"), index=False)
    calls[res] = obs[col].astype(str).map(dict(zip(tab.cluster.astype(str), tab.call)))
    obs[f"npc_subtype_res{res}"] = calls[res].values
obs["npc_subtype"] = calls[CALL_RES].values
print(obs["npc_subtype"].value_counts().to_string())

pd.DataFrame([{"resolution": r, "n_clusters": obs[f"leiden_sub_{r}"].nunique(),
               "agreement_with_res0.5": (calls[r] == calls[CALL_RES]).mean()} for r in RESOLUTIONS]
             ).to_csv(out("Resolution_stability.csv"), index=False)

# ---- 7. outputs --------------------------------------------------------------------
cols = (["batch", "DAY", "COND", L1, L2, L3] + [f"leiden_sub_{r}" for r in RESOLUTIONS] + ["npc_subtype"]
        + [f"npc_subtype_res{r}" for r in RESOLUTIONS] + ["phase_sub", "S_score_sub", "G2M_score_sub"]
        + [f"score_{s}" for s in SIGNATURES] + [f"pos_{s}" for s in SIGNATURES])
obs[cols].to_csv(out("subtype_calls.csv"))
pd.crosstab(obs["npc_subtype"], obs["batch"]).to_csv(out("npc_subtype_by_sample.csv"))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
xy_full = np.asarray(full.obsm["X_umap"])
axes[1].scatter(xy_full[~mask, 0], xy_full[~mask, 1], c="#D9D9D9", s=1, linewidths=0, rasterized=True)
for ax, xy, title in [(axes[0], sub.obsm["X_umap"], "Subset UMAP"), (axes[1], xy_full[mask], "Full UMAP")]:
    ax.scatter(xy[:, 0], xy[:, 1], c=obs["npc_subtype"].map(SUBTYPE_COLORS), s=1, linewidths=0, rasterized=True)
    ax.set_title(title); ax.set_axis_off()
axes[1].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=SUBTYPE_COLORS[t], label=t)
                        for t in obs["npc_subtype"].unique()], frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
fig.savefig(out("UMAP_npc_subtype.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

sub.X = sub.layers["lognorm"]
sc.pl.dotplot(sub, {s: g for s, g in sigs.items() if g}, groupby=f"leiden_sub_{CALL_RES}",
              standard_scale="var", show=False, return_fig=True).savefig(
    out(f"Dotplot_markers_res{CALL_RES}.png"), dpi=300, bbox_inches="tight")
