#!/usr/bin/env python3
"""
Script 7 - Final cell-type labels, removal of off-target cells, final UMAPs and composition per sample.

Rules, in this order:
  1. remove Leiden clusters (Script 2, res 0.5) in which >= 50 % of HNOCA-labelled cells (>= 20 labelled cells)
     are MC or NC Derivatives (mesenchymal / neural-crest island)
  2. remove MC / NC Derivatives cells outside these clusters
  3. remove Glioblast and EC cells (HNOCA level 1)
  4. Neuroepithelium / RG / IP from Script 6 (Script 6 "NPC" is named RG)
  5. Neuron = HNOCA level 1 Neuron
  6. everything else = Unassigned (kept)

Input : output/04_annotated/annotated.h5ad, output/06_progenitor_subtypes/subtype_calls.csv
Output: output/07_final_annotation/  final_labels.csv (reference for the final labels), Island_cluster_table.csv,
        Removed_cells_by_sample.csv, Composition_final_by_sample_*.csv, Crosstab_leiden_0.5_vs_final_label.csv,
        00_UMAP_removed_cells, 01_UMAP_final_label, 02_UMAP_final_label_by_sample, 03_Composition_final_by_sample,
        final_annotated.h5ad (copy of annotated.h5ad with final_label / final_exclusion / final_keep)
Run from the project root:  python scripts/Script_7_FinalAnnotation.py
"""
import os
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

IN_H5AD       = "output/04_annotated/annotated.h5ad"
SUBTYPE_CALLS = "output/06_progenitor_subtypes/subtype_calls.csv"
OUT_DIR       = "output/07_final_annotation"
OUT_H5AD      = os.path.join(OUT_DIR, "final_annotated.h5ad")
HNOCA, CLUSTER = "HNOCA_cell_type", "leiden_0.5"
ISLAND_LABELS, ISLAND_MIN_FRAC, ISLAND_MIN_LABELLED = ["MC", "NC Derivatives"], 0.5, 20
REMOVE_LABELS = ["Glioblast", "EC"]
RENAME = {"NPC": "RG"}

SAMPLES = ["day15_ctr", "day15_shroom3", "day21_ctr", "day21_shroom3"]
SAMPLE_COLORS = {"day15_ctr": "#0A5CA1", "day21_ctr": "#0A5CA1", "day15_shroom3": "#DE8E08", "day21_shroom3": "#DE8E08"}
LABELS = ["Neuroepithelium", "RG", "IP", "Neuron", "Unassigned"]           # also the bar order, bottom -> top
COLORS = {"Neuroepithelium": "#C9663A", "RG": "#E9A272", "IP": "#74B48F", "Neuron": "#7E8CC6", "Unassigned": "#C9C9C9"}
REMOVED_COLORS = ["#A6761D", "#E6AB02", "#666666", "#8C564B", "#17BECF"]

os.makedirs(OUT_DIR, exist_ok=True)
out = lambda f: os.path.join(OUT_DIR, f)
rng = np.random.default_rng(0)

a = ad.read_h5ad(IN_H5AD, backed="r")
obs, umap = a.obs.copy(), np.asarray(a.obsm["X_umap"])[:, :2]
a.file.close()
lvl1 = obs[HNOCA].astype(object)
cl = obs[CLUSTER].astype(str)
batch = obs["batch"].astype(str)
npc = pd.read_csv(SUBTYPE_CALLS, index_col=0)["npc_subtype"].reindex(obs.index)

# ---- 1. MC / NC island = Leiden clusters dominated by MC / NC Derivatives -------------
is_isl = lvl1.isin(ISLAND_LABELS)
tab = pd.DataFrame({"n_cells": cl.value_counts(), "n_hnoca_labelled": lvl1.notna().groupby(cl).sum(),
                    "n_island_label": is_isl.groupby(cl).sum()})
tab["frac_island_of_labelled"] = tab["n_island_label"] / tab["n_hnoca_labelled"].replace(0, np.nan)
island = tab.index[(tab["frac_island_of_labelled"] >= ISLAND_MIN_FRAC)
                   & (tab["n_hnoca_labelled"] >= ISLAND_MIN_LABELLED)].tolist()
tab["island"] = tab.index.isin(island)
tab.sort_values("frac_island_of_labelled", ascending=False).to_csv(out("Island_cluster_table.csv"))
print(f"Island clusters ({CLUSTER}): {island}")

# ---- 2-6. exclusion reason and final label per cell -------------------------------------
reason = pd.Series("kept", index=obs.index, dtype=object, name="final_exclusion")
reason[cl.isin(island)] = "MC/NC island (cluster)"
reason[~cl.isin(island) & is_isl] = "MC/NC label (outside island)"
for lab in REMOVE_LABELS:
    reason[(reason == "kept") & (lvl1 == lab)] = f"{lab} (HNOCA)"
keep = reason == "kept"

final = pd.Series(np.nan, index=obs.index, dtype=object, name="final_label")
final[keep & npc.notna()] = npc[keep & npc.notna()].replace(RENAME)
final[keep & npc.isna() & (lvl1 == "Neuron")] = "Neuron"
final[keep & final.isna()] = "Unassigned"

# ---- tables -------------------------------------------------------------------------
pd.DataFrame({"batch": batch, "DAY": obs["DAY"], "COND": obs["COND"], HNOCA: lvl1, "npc_subtype": npc,
              CLUSTER: cl, "final_label": final, "final_exclusion": reason}).to_csv(out("final_labels.csv"))
rem = pd.crosstab(reason, batch)[SAMPLES]
pd.concat({"n": rem, "pct_of_postQC": (rem / rem.sum() * 100).round(2)}, axis=1).to_csv(out("Removed_cells_by_sample.csv"))
comp = pd.crosstab(final[keep], batch[keep]).reindex(index=LABELS, columns=SAMPLES, fill_value=0)
frac = comp / comp.sum()
comp.to_csv(out("Composition_final_by_sample_counts.csv"))
(frac * 100).round(2).to_csv(out("Composition_final_by_sample_fractions.csv"))
pd.crosstab(cl, final.fillna("removed")).to_csv(out(f"Crosstab_{CLUSTER}_vs_final_label.csv"))
print((frac * 100).round(1).to_string())


def legend(ax, labels, colors, counts=None):
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=colors[l],
                              label=f"{l} (n={counts[l]:,})" if counts else l) for l in labels],
              loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)


def save(fig, name, formats=("png", "pdf")):
    for ext in formats:
        fig.savefig(out(f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


pt = lambda n: float(np.clip(30000 / n, 0.3, 8))

# 00 removed cells
rlabs = [r for r in rem.index if r != "kept"]
rcol = dict(zip(rlabs, REMOVED_COLORS))
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(*umap[keep.values].T, s=pt(len(obs)), c="#E6E6E6", lw=0, rasterized=True)
rr = rng.permutation(np.where(~keep.values)[0])
ax.scatter(*umap[rr].T, s=max(pt(len(obs)) * 3, 2), c=[rcol[x] for x in reason.values[rr]], lw=0, rasterized=True)
ax.set_title(f"Removed cells (n={len(rr):,}); kept in grey"); ax.set_xticks([]); ax.set_yticks([])
legend(ax, rlabs, rcol, {r: int((reason == r).sum()) for r in rlabs})
save(fig, "00_UMAP_removed_cells")

# 01 final labels, all samples
idx = rng.permutation(np.where(keep.values)[0])
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(*umap[idx].T, s=pt(len(idx)), c=[COLORS[x] for x in final.values[idx]], lw=0, rasterized=True)
ax.set_title(f"Final cell types (n={len(idx):,})"); ax.set_xticks([]); ax.set_yticks([])
legend(ax, LABELS, COLORS, comp.sum(axis=1).to_dict())
save(fig, "01_UMAP_final_label")

# 02 per sample, other samples in grey
fig, axes = plt.subplots(2, 2, figsize=(10.4, 9.6))
for ax, s in zip(axes.ravel(), SAMPLES):
    ins = batch.values[idx] == s
    ax.scatter(*umap[idx[~ins]].T, s=pt(len(idx)), c="#E6E6E6", lw=0, rasterized=True)
    ax.scatter(*umap[idx[ins]].T, s=pt(ins.sum()) * 0.6, c=[COLORS[x] for x in final.values[idx[ins]]],
               lw=0, rasterized=True)
    ax.set_title(f"{s} (n={ins.sum():,})", color=SAMPLE_COLORS[s], fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
legend(axes[0, 1], LABELS, COLORS)
fig.tight_layout()
save(fig, "02_UMAP_final_label_by_sample")

# 03 composition per sample (stacked bar)
fig, ax = plt.subplots(figsize=(1.6 * len(SAMPLES) + 4, 6))
bottom = np.zeros(len(SAMPLES))
for l in LABELS:
    v = frac.loc[l].values
    ax.bar(range(len(SAMPLES)), v, bottom=bottom, color=COLORS[l], edgecolor="white", linewidth=0.4, label=l)
    for x, (b, vi) in enumerate(zip(bottom, v)):
        if vi >= 0.03:
            ax.text(x, b + vi / 2, f"{vi * 100:.1f}%", ha="center", va="center", fontsize=8,
                    color="white" if l in ("Neuroepithelium", "Neuron") else "black")
    bottom += v
ax.set_xticks(range(len(SAMPLES)))
ax.set_xticklabels([f"{s}\n(n={comp[s].sum():,})" for s in SAMPLES])
for t, s in zip(ax.get_xticklabels(), SAMPLES):
    t.set_color(SAMPLE_COLORS[s])
ax.set_ylabel("Fraction of cells"); ax.set_ylim(0, 1)
h, lb = ax.get_legend_handles_labels()
ax.legend(h[::-1], lb[::-1], bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
save(fig, "03_Composition_final_by_sample", ("png", "pdf", "svg"))

# ---- self-contained copy of the annotated object with the final labels (all cells; filter with final_keep) ----
full = ad.read_h5ad(IN_H5AD)
cats = [l for l in LABELS if (final == l).any()]
full.obs["final_label"] = pd.Categorical(final.values, categories=cats)
full.obs["final_exclusion"] = pd.Categorical(reason.values)
full.obs["final_keep"] = keep.values
full.uns["final_label_colors"] = [COLORS[c] for c in cats]
full.write_h5ad(OUT_H5AD, compression="gzip")
