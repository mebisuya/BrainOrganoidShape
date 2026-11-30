#!/usr/bin/env python3
"""
Script 5 - Marker expression (weighted kernel density + log2(CP10k+1) expression on the UMAP) and cell-cycle phase.

Input : output/04_annotated/annotated.h5ad              (Script 4)
        output/07_final_annotation/final_labels.csv     (Script 7; per-sample pages use only the kept cells)
        scripts/custom_markers.txt
Output: output/05_markers_cellcycle/
        Density_<section>.pdf             density | expression for every marker-panel gene (all post-QC cells)
        PerSample_<gene>.pdf/.png, PerSample_genes_summary.csv, PerSample_genes_by_final_label.csv
        CellCycle_UMAP, CellCycle_fraction_by_sample, CellCycle_phase_concordance.csv
Run after Script 7, from the project root:  python scripts/Script_5_MarkerDensity_CellCycle.py
"""
import os
import re
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

IN_H5AD      = "output/04_annotated/annotated.h5ad"
FINAL_LABELS = "output/07_final_annotation/final_labels.csv"
MARKERS      = "scripts/custom_markers.txt"
OUT_DIR      = "output/05_markers_cellcycle"
PER_SAMPLE_GENES = ["SHROOM3", "SOX2", "PAX6", "NES", "VIM", "FABP7", "PROM1", "HOPX", "FAM107A",
                    "PTPRZ1", "LIFR", "EOMES", "NEUROG2", "DCX", "TUBB3", "MAP2", "TBR1"]

# Seurat cc.genes.updated.2019
S_GENES = ["MCM5", "PCNA", "TYMS", "FEN1", "MCM7", "MCM4", "RRM1", "UNG", "GINS2", "MCM6", "CDCA7", "DTL",
           "PRIM1", "UHRF1", "CENPU", "HELLS", "RFC2", "POLR1B", "NASP", "RAD51AP1", "GMNN", "WDR76", "SLBP",
           "CCNE2", "UBR7", "POLD3", "MSH2", "ATAD2", "RAD51", "RRM2", "CDC45", "CDC6", "EXO1", "TIPIN",
           "DSCC1", "BLM", "CASP8AP2", "USP1", "CLSPN", "POLA1", "CHAF1B", "MRPL36", "E2F8"]
G2M_GENES = ["HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A", "NDC80", "CKS2", "NUF2", "CKS1B",
             "MKI67", "TMPO", "CENPF", "TACC3", "PIMREG", "SMC4", "CCNB2", "CKAP2L", "CKAP2", "AURKB", "BUB1",
             "KIF11", "ANP32E", "TUBB4B", "GTSE1", "KIF20B", "HJURP", "CDCA3", "JPT1", "CDC20", "TTK",
             "CDC25C", "KIF2C", "RANGAP1", "NCAPD2", "DLGAP5", "CDCA2", "CDCA8", "ECT2", "KIF23", "HMMR",
             "AURKA", "PSRC1", "ANLN", "LBR", "CKAP5", "CENPE", "CTCF", "NEK2", "G2E3", "GAS2L3", "CBX5", "CENPA"]
ALIASES = {"CENPU": "MLF1IP", "PIMREG": "FAM64A", "JPT1": "HN1"}
PHASE_COLORS = {"G1": "#F8766D", "S": "#619CFF", "G2M": "#00BA38"}
EXPR_CMAP = LinearSegmentedColormap.from_list("grey_blue", ["#D3D3D3", "#6A5ACD", "#0000FF"])
EXPR_LABEL = "log2(CP10k+1)"

os.makedirs(OUT_DIR, exist_ok=True)
out = lambda f: os.path.join(OUT_DIR, f)

# ---- load and normalise (all post-QC cells) ---------------------------------------
adata = sc.read_h5ad(IN_H5AD)
adata.X = sp.csr_matrix(adata.layers["counts"], dtype=np.float32)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata, base=2)
X = sp.csc_matrix(adata.X)
gidx = {g: i for i, g in enumerate(adata.var_names)}
xy = np.asarray(adata.obsm["X_umap"])[:, :2]
batch = adata.obs["batch"].astype(str).values
samples = sorted(set(batch))


def resolve(g):
    return g if g in gidx else (ALIASES.get(g) if ALIASES.get(g) in gidx else None)


def expr(g):
    return X[:, gidx[g]].toarray().ravel()


class KDE:
    """Weighted 2-D kernel density on the UMAP (grid + Gaussian filter; Scott's bandwidth)."""
    def __init__(self, xy, grid_n=300):
        self.xy = xy
        pad = 0.05 * (xy.max(0) - xy.min(0))
        lo, hi = xy.min(0) - pad, xy.max(0) + pad
        self.xe, self.ye = np.linspace(lo[0], hi[0], grid_n + 1), np.linspace(lo[1], hi[1], grid_n + 1)
        self.xc, self.yc = (self.xe[1:] + self.xe[:-1]) / 2, (self.ye[1:] + self.ye[:-1]) / 2
        bw = xy.std(0) * len(xy) ** (-1 / 6)
        self.sigma = bw / np.array([self.xe[1] - self.xe[0], self.ye[1] - self.ye[0]])

    def density(self, w):                     # un-normalised density at every cell
        H, _, _ = np.histogram2d(self.xy[:, 0], self.xy[:, 1], bins=[self.xe, self.ye], weights=w)
        H = gaussian_filter(H, sigma=self.sigma, mode="constant")
        return RegularGridInterpolator((self.xc, self.yc), H, bounds_error=False, fill_value=0)(self.xy)


def panel(ax, xy, values, cmap, vmax, title, pt, bg=None):
    if bg is not None:
        ax.scatter(bg[:, 0], bg[:, 1], c="#EDEDED", s=pt * 0.6, linewidths=0, rasterized=True)
    o = np.argsort(values)
    s = ax.scatter(xy[o, 0], xy[o, 1], c=values[o], cmap=cmap, vmin=0, vmax=max(vmax, 1e-6), s=pt,
                   linewidths=0, rasterized=True)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal", adjustable="datalim")
    plt.colorbar(s, ax=ax, fraction=0.04, pad=0.01)


# ---- Part 1: density | expression for every marker-panel gene (all cells) ----------------
sections, sec = {}, "markers"
for line in open(MARKERS):
    line = line.strip()
    if re.match(r"^#\s*\d+\s+\S", line):
        sec = line.lstrip("#").strip()
    elif line and not line.startswith("#"):
        sections.setdefault(sec, []).append(line)

kde = KDE(xy)
pt = float(np.clip(120000 / adata.n_obs, 0.3, 8))
for sec, genes in sections.items():
    genes = [resolve(g) for g in genes if resolve(g)]
    if not genes:
        continue
    num, name = re.match(r"(\d+)\s+(.*)", sec).groups()
    with PdfPages(out(f"Density_{int(num):02d}_{re.sub(r'[^A-Za-z0-9]+', '_', name)[:40]}.pdf")) as pdf:
        for k in range(0, len(genes), 4):
            chunk = genes[k:k + 4]
            fig, axes = plt.subplots(len(chunk), 2, figsize=(10, 4.4 * len(chunk)), squeeze=False)
            for i, g in enumerate(chunk):
                e = expr(g)
                d = kde.density(e)
                panel(axes[i, 0], xy, d / (d.max() or 1), "viridis", 1, f"{g} (density)", pt)
                q = np.quantile(e[e > 0], 0.99) if (e > 0).any() else 1
                panel(axes[i, 1], xy, e, EXPR_CMAP, q, f"{g} ({EXPR_LABEL}; {(e > 0).mean() * 100:.1f}% >0)", pt)
            fig.suptitle(sec)
            fig.tight_layout()
            pdf.savefig(fig, dpi=150)
            plt.close(fig)

# ---- Part 2: selected genes per sample (cells kept in the final annotation only) ------------
fl = pd.read_csv(FINAL_LABELS, index_col=0).reindex(adata.obs_names)
assert fl["final_exclusion"].notna().all(), "barcodes missing from final_labels.csv"
keep = (fl["final_exclusion"] == "kept").values
xy_k, b_k, lab_k = xy[keep], batch[keep], fl["final_label"].astype(str).values[keep]
kde_k = KDE(xy_k)
pt_k = float(np.clip(120000 / keep.sum(), 0.3, 8))

genes = [(g, resolve(g)) for g in PER_SAMPLE_GENES if resolve(g)]
q99 = {}
for g, v in genes:
    e = expr(v)[keep]
    q99[g] = np.quantile(e[e > 0], 0.99) if (e > 0).any() else 0
emax = max(q99.values())                     # one expression range for all genes and samples
pd.Series(q99, name="q99_expressing").to_csv(out("PerSample_genes_q99.csv"), index_label="gene")
print(f"Shared expression scale: 0-{emax:.2f} {EXPR_LABEL}")

summary, by_type = [], []
for g, v in genes:
    e = expr(v)[keep]
    dens = {s: kde_k.density(e * (b_k == s)) for s in samples}
    dmax = max(d.max() for d in dens.values()) or 1   # density scaled to the max over all samples
    fig, axes = plt.subplots(len(samples) + 1, 2, figsize=(10, 4.2 * (len(samples) + 1)), squeeze=False)
    d_all = sum(dens.values())
    panel(axes[0, 0], xy_k, d_all / (d_all.max() or 1), "viridis", 1, f"All samples - {g} density", pt_k)
    panel(axes[0, 1], xy_k, e, EXPR_CMAP, emax, f"All samples - {g} ({(e > 0).mean() * 100:.1f}% >0)", pt_k)
    rows = [("all_samples", e)]
    for i, s in enumerate(samples, 1):
        m = b_k == s
        panel(axes[i, 0], xy_k[m], dens[s][m] / dmax, "viridis", 1, f"{s} - {g} density", pt_k, bg=xy_k[~m])
        panel(axes[i, 1], xy_k[m], e[m], EXPR_CMAP, emax, f"{s} - {g} ({(e[m] > 0).mean() * 100:.1f}% >0)",
              pt_k, bg=xy_k[~m])
        rows.append((s, e[m]))
    fig.suptitle(f"{g}; expression scale 0-{emax:.2f} {EXPR_LABEL} (all genes)")
    fig.tight_layout()
    fig.savefig(out(f"PerSample_{g}.pdf"), dpi=150)       # one file per gene keeps memory low
    fig.savefig(out(f"PerSample_{g}.png"), dpi=300)
    plt.close(fig)
    summary += [{"gene": g, "sample": s, "n_cells": len(x), "pct_cells_gt0": (x > 0).mean() * 100,
                 "mean_log2_all_cells": x.mean(), "mean_log2_expressing": x[x > 0].mean() if (x > 0).any() else 0}
                for s, x in rows]
    t = (pd.DataFrame({"cell_type": lab_k, "sample": b_k, "expr": e})
         .groupby(["cell_type", "sample"])["expr"]
         .agg(n_cells="size", pct_cells_gt0=lambda x: (x > 0).mean() * 100, mean_log2="mean").reset_index())
    by_type.append(t.assign(gene=g))
pd.DataFrame(summary).round(4).to_csv(out("PerSample_genes_summary.csv"), index=False)
pd.concat(by_type).round(4).to_csv(out("PerSample_genes_by_final_label.csv"), index=False)

# ---- Part 3: cell-cycle phase ----------------------------------------------------
s_genes = [resolve(g) for g in S_GENES if resolve(g)]
g_genes = [resolve(g) for g in G2M_GENES if resolve(g)]
print(f"Cell-cycle genes on the panel: S {len(s_genes)}/{len(S_GENES)}, G2M {len(g_genes)}/{len(G2M_GENES)}")
phase = pd.Series(index=adata.obs_names, dtype=object)
for s in samples:                            # rescored per sample, as in the facility's Seurat scoring
    sub = adata[batch == s].copy()
    sc.tl.score_genes_cell_cycle(sub, s_genes=s_genes, g2m_genes=g_genes, random_state=0)
    phase[sub.obs_names] = sub.obs["phase"].astype(str)
facility = adata.obs["Phase"].astype(str)
pd.crosstab(facility, phase.values, rownames=["facility"], colnames=["recomputed"]).to_csv(
    out("CellCycle_phase_concordance.csv"))
print(f"Facility vs recomputed phase agreement: {(facility.values == phase.values).mean() * 100:.1f}%")

o = np.random.default_rng(0).permutation(adata.n_obs)
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(xy[o, 0], xy[o, 1], c=facility.iloc[o].map(PHASE_COLORS).fillna("#BBBBBB"), s=pt,
           linewidths=0, rasterized=True)
ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=p) for p, c in PHASE_COLORS.items()],
          frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
ax.set_xticks([]); ax.set_yticks([]); ax.set_title("Cell-cycle phase")
for ext in ("png", "pdf"):
    fig.savefig(out(f"CellCycle_UMAP.{ext}"), dpi=300, bbox_inches="tight")
plt.close(fig)

frac = pd.crosstab(batch, facility.values, normalize="index", rownames=["sample"], colnames=["phase"])[["G1", "S", "G2M"]]
frac.assign(n_cells=pd.Series(batch).value_counts()).to_csv(out("CellCycle_fraction_by_sample.csv"))
ax = frac.plot.bar(stacked=True, color=[PHASE_COLORS[p] for p in frac.columns], width=0.75, figsize=(6, 4.5))
ax.set_ylabel("Fraction of cells"); ax.set_xlabel(""); ax.legend(frameon=False, bbox_to_anchor=(1, 0.5), loc="center left")
for ext in ("png", "pdf", "svg"):
    plt.savefig(out(f"CellCycle_fraction_by_sample.{ext}"), dpi=300, bbox_inches="tight")
plt.close("all")
