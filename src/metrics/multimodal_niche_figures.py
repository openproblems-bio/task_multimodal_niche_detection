"""Figures that compare the multimodal niches of every method with its RNA-only and protein-only niches.

For every dataset it draws two figures:

- sankey_all_methods.png: one Sankey plot per method, side by side. RNA-only niches on the left,
  multimodal niches in the middle, protein-only niches on the right; box height and band width are
  numbers of cells. Bands are coloured by the cohesion of the niche they start from: the probability
  that two cells of that niche end up in the same multimodal niche (1 = the niche stays together,
  low = it is scattered). Cohesion does not depend on the size of the niche. The middle boxes give
  the cohesion of the multimodal niche in the RNA-only and in the protein-only run: does it come
  from one RNA niche, from one protein niche, from both or from neither?
- cme_multimodal.png: cross-method entropy (CME) of the multimodal runs, as in Sun et al., Nature
  Methods 23, 1814-1826 (2026). The niches of every method are matched to those of a reference
  method (Hungarian matching on the cell overlap); per cell, the entropy of the matched labels across
  methods; every method is the reference once and the entropies are averaged. Divided by
  log(number of methods), so 0 = all methods put the cell in the same niche, 1 = all differ.

Inputs: one --dataset per dataset, as many as you like:

  --dataset NICHES [SDATA [SHAPES]]
      NICHES  niches.csv, as python/run_benchmark.py writes it: one row per cell, one column per run
              (the columns named in METHODS below). The name of its folder is the dataset name.
      SDATA   the SpatialData (.zarr) of the dataset, for the CME map (optional: without it only
              cme_multimodal.csv is written, no map)
      SHAPES  the shapes in the SpatialData with one polygon per cell, e.g. cell_boundaries (optional:
              without it cells or spots are drawn as dots, e.g. for Visium, where the shapes are points)
  --out   output folder; every dataset gets <out>/<dataset name>/ with sankey_all_methods.png,
          cme_multimodal.png and cme_multimodal.csv

Example:

    python multimodal_niche_figures.py --out figures/multimodal_niche_figures \\
      --dataset results_draft/python/kidney_multimodal/niches.csv \\
                path/to/Xenium_V1_Human_Kidney_FFPE.crop.spatialdata.zarr cell_boundaries \\
      --dataset results_draft/python/greenwald2024_zh1007nec/niches.csv \\
                path/to/greenwald2024_zh1007nec.spatialdata.zarr

A dataset whose files are missing is skipped with a message; the others still run.

It needs pandas, numpy, scipy, matplotlib and spatialdata; the spatialleiden_gve_wnn env has them all.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spatialdata as sd
from matplotlib.collections import PolyCollection
from scipy.optimize import linear_sum_assignment

# method -> its RNA-only, protein-only and multimodal run, i.e. the columns of niches.csv
METHODS = {
  "SEDR": ("sedr_rna", "sedr_protein", "sedr_combined"),
  "scNiche": ("scniche_rna", "scniche_protein", "scniche_combined"),
  "SpatialLeiden-gve": ("spatialleiden_gve_wnn_rna", "spatialleiden_gve_wnn_protein", "spatialleiden_gve_wnn"),
}
CMAP = plt.get_cmap("viridis")
MOD_COL = {"RNA": "#C44E52", "protein": "#4C72B0"}

parser = argparse.ArgumentParser(description="Sankey plots (RNA-only -> multimodal <- protein-only) for every "
                                 "method and the cross-method entropy (CME) map of the multimodal runs.")
parser.add_argument("--dataset", nargs="+", action="append", required=True, metavar="NICHES [SDATA [SHAPES]]",
                    help="niches.csv, optionally the SpatialData .zarr (for the CME map) and the shapes with one "
                    "polygon per cell (e.g. cell_boundaries; without: dots). Repeat for more datasets.")
parser.add_argument("--out", type=Path, required=True, help="output folder; one subfolder per dataset")
parser.add_argument("--n-cols", type=int, default=3, help="Sankey plots per row (default 3)")
parser.add_argument("--min-flow", type=int, default=10, help="bands with fewer cells are not drawn (default 10)")
args = parser.parse_args()
for d in args.dataset:
  if len(d) > 3:
    parser.error(f"--dataset takes at most 3 values (NICHES SDATA SHAPES), got {d}")

N_COLS, MIN_FLOW = args.n_cols, args.min_flow


def by_size(labels):
  """Niche ids 0..k-1, 0 = the largest niche (the ids in niches.csv are arbitrary)."""
  labels = pd.Series(labels)
  return labels.map({niche: i for i, niche in enumerate(labels.value_counts().index)}).to_numpy()


def cohesion(a, b):
  """For every niche of a: the probability that two of its cells are in the same niche of b."""
  counts = pd.crosstab(a, b).to_numpy().astype(float)
  return pd.Series(((counts / counts.sum(axis=1, keepdims=True)) ** 2).sum(axis=1), index=np.unique(a))


def band(ax, x0, x1, top0, bottom0, top1, bottom1, color):
  """An S-shaped band from x0 (between bottom0 and top0) to x1 (between bottom1 and top1)."""
  t = np.linspace(0, 1, 50)
  s = 3 * t**2 - 2 * t**3
  x = x0 + (x1 - x0) * t
  top, bottom = top0 + (top1 - top0) * s, bottom0 + (bottom1 - bottom0) * s
  ax.fill(np.r_[x, x[::-1]], np.r_[top, bottom[::-1]], color=color, alpha=0.6, lw=0)


def stack(sizes, order, gap=0.012):
  """Boxes stacked from y = 1 downwards: (top, bottom) of every box, and the height of one cell."""
  scale = (1 - gap * (len(order) - 1)) / sizes.sum()
  boxes, y = {}, 1.0
  for niche in order:
    boxes[niche] = (y, y - sizes[niche] * scale)
    y -= sizes[niche] * scale + gap
  return boxes, scale


def sankey(ax, niches, method):
  rna, protein, multi = (niches[run] for run in METHODS[method])
  x_rna, x_mid0, x_mid1, x_protein, width = 0.04, 0.44, 0.56, 0.96, 0.025
  mid_counts = pd.crosstab(rna, multi)
  mid = list(mid_counts.columns)
  mid_boxes, scale = stack(mid_counts.sum(axis=0), mid)
  mean_cohesion = {}

  for labels, modality, x_side, x_mid in [(rna, "RNA", x_rna, x_mid0), (protein, "protein", x_protein, x_mid1)]:
    counts = pd.crosstab(labels, multi)
    coh = cohesion(labels, multi)
    mean_cohesion[modality] = coh.mean()
    # side boxes in the order of where their cells go in the middle, so that fewer bands cross
    centre = (counts * np.arange(counts.shape[1])).sum(axis=1) / counts.sum(axis=1)
    order = list(centre.sort_values().index)
    side_boxes, _ = stack(counts.sum(axis=1), order)
    side_y = {niche: side_boxes[niche][0] for niche in order}
    mid_y = {niche: mid_boxes[niche][0] for niche in mid}
    for s in order:
      for t in mid:
        h = counts.loc[s, t] * scale
        if counts.loc[s, t] >= MIN_FLOW:
          band(ax, x_side, x_mid, side_y[s], side_y[s] - h, mid_y[t], mid_y[t] - h, CMAP(coh[s]))
        side_y[s] -= h
        mid_y[t] -= h
    for s in order:
      top, bottom = side_boxes[s]
      x = x_side - width if modality == "RNA" else x_side
      ax.add_patch(plt.Rectangle((x, bottom), width, top - bottom, color=MOD_COL[modality]))
      ax.text(x - 0.01 if modality == "RNA" else x + width + 0.01, (top + bottom) / 2,
              f"C{s} ({int(counts.loc[s].sum())}) · coh {coh[s]:.2f}", fontsize=8, va="center",
              ha="right" if modality == "RNA" else "left")

  # middle boxes: the cohesion of the multimodal niche in the RNA-only and in the protein-only run
  from_rna, from_protein = cohesion(multi, rna), cohesion(multi, protein)
  for t in mid:
    top, bottom = mid_boxes[t]
    ax.add_patch(plt.Rectangle((x_mid0, bottom), x_mid1 - x_mid0, top - bottom, color="#3A4558"))
    text = f"C{t} ({(multi == t).sum()})"
    if top - bottom > 0.045:  # room for a second line
      text += f"\nRNA {from_rna[t]:.2f} · prot {from_protein[t]:.2f}"
    if top - bottom > 0.02:  # room for one line
      ax.text(0.5, (top + bottom) / 2, text, color="white", ha="center", va="center", fontsize=7.5, linespacing=1.1)

  for x, name, color in [(x_rna - width / 2, "RNA only", MOD_COL["RNA"]), (0.5, "multimodal", "black"),
                         (x_protein + width / 2, "protein only", MOD_COL["protein"])]:
    ax.text(x, 1.03, name, ha="center", fontsize=10, color=color, fontweight="bold")
  ax.set(xlim=(-0.25, 1.25), ylim=(-0.01, 1.01))
  ax.axis("off")
  ax.set_title(f"{method}\nmean cohesion: RNA-only niches {mean_cohesion['RNA']:.2f} · "
               f"protein-only niches {mean_cohesion['protein']:.2f}", fontsize=12, pad=28)


def match_to(labels, reference):
  """The niches of labels, renamed to their Hungarian partner niche in reference."""
  counts = pd.crosstab(labels, reference)
  rows, cols = linear_sum_assignment(-counts.to_numpy())
  mapping = dict(zip(counts.index[rows], counts.columns[cols]))
  # niches without a partner (if a run has more niches than the reference) keep a name of their own
  mapping |= {niche: f"unmatched {niche}" for niche in counts.index if niche not in mapping}
  return pd.Series(labels).map(mapping).to_numpy()


def cross_method_entropy(labellings):
  """Per cell: entropy of the matched labels across methods, averaged over every method as reference."""
  entropies = []
  for reference in labellings:
    matched = np.stack([match_to(labels, reference) for labels in labellings], axis=1).astype(str)
    entropy = np.zeros(len(reference))
    for niche in np.unique(matched):
      p = (matched == niche).mean(axis=1)
      entropy -= p * np.log(np.where(p > 0, p, 1))
    entropies.append(entropy / np.log(len(labellings)))
  return np.mean(entropies, axis=0)



for niches_path, sdata_path, shapes in ((d + [None, None])[:3] for d in args.dataset):
  niches_path, sdata_path = Path(niches_path), Path(sdata_path) if sdata_path else None
  dataset_id = niches_path.parent.name
  dataset_out = args.out / dataset_id
  print(f"\n=== {dataset_id}", flush=True)
  if not niches_path.exists() or (sdata_path and not sdata_path.exists()):
    print(f"skipped: needs {niches_path}" + (f" and {sdata_path}" if sdata_path else ""), flush=True)
    continue
  dataset_out.mkdir(parents=True, exist_ok=True)

  niches = pd.read_csv(niches_path, index_col=0)
  niches.index = niches.index.astype(str)
  runs = [run for runs in METHODS.values() for run in runs]
  missing = set(runs) - set(niches.columns)
  if missing:
    sys.exit(f"{niches_path} has no column {missing}")
  niches = pd.DataFrame({run: by_size(niches[run]) for run in runs}, index=niches.index)

  # Sankey plots, side by side
  n_rows = int(np.ceil(len(METHODS) / N_COLS))
  n_cols = min(N_COLS, len(METHODS))
  fig, axs = plt.subplots(n_rows, n_cols, figsize=(10 * n_cols, 8.5 * n_rows + 1), squeeze=False)
  for ax, method in zip(axs.flat, METHODS):
    sankey(ax, niches, method)
  for ax in axs.flat[len(METHODS):]:
    ax.axis("off")
  colours = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1))
  colourbar = fig.colorbar(colours, ax=axs, orientation="horizontal", shrink=0.35, pad=0.03, aspect=45)
  colourbar.solids.set_alpha(0.6)
  colourbar.set_label("band colour: cohesion of the niche it starts from (1 = stays together in one multimodal "
                      "niche, low = scattered)   ·   middle boxes: cohesion of the multimodal niche in the "
                      "RNA-only / protein-only run", fontsize=10)
  fig.suptitle(f"{dataset_id}, {len(niches)} cells", fontsize=15, y=1.06)
  fig.savefig(dataset_out / "sankey_all_methods.png", dpi=130, bbox_inches="tight")
  plt.close(fig)

  # CME of the multimodal runs (needs only niches.csv)
  cells = niches.index
  cme = cross_method_entropy([niches[runs[2]].to_numpy() for runs in METHODS.values()])
  pd.Series(cme, index=cells, name="cme").to_csv(dataset_out / "cme_multimodal.csv")
  summary = f"mean {cme.mean():.2f} · all agree {np.mean(cme < 1e-9):.0%} · all differ {np.mean(cme > 1 - 1e-9):.0%}"

  # ... and as a map (needs the SpatialData)
  if sdata_path:
    sdata = sd.read_zarr(sdata_path)
    table = sdata["table"]
    order = pd.Index(table.obs_names.astype(str))
    if set(order) != set(cells):
      sys.exit(f"{niches_path} and {sdata_path} have different cells")
    values = pd.Series(cme, index=cells).loc[order].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 7.5))
    if shapes:
      polygons = [np.asarray(shape.exterior.coords) for shape in sdata[shapes].geometry.loc[table.obs_names]]
      cells_drawn = PolyCollection(polygons, array=values, cmap="magma_r", clim=(0, 1), edgecolor="white", linewidth=0.1)
      ax.add_collection(cells_drawn)
      ax.autoscale_view()
    else:
      cells_drawn = ax.scatter(*np.asarray(table.obsm["spatial"]).T, c=values, cmap="magma_r", vmin=0, vmax=1,
                               s=min(60, 40_000 / len(cells)), lw=0)
    ax.set(aspect=1, xticks=[], yticks=[])
    ax.invert_yaxis()
    ax.set_title(f"{dataset_id}: cross-method entropy of the multimodal runs\n({', '.join(METHODS)})  {summary}",
                 fontsize=11)
    fig.colorbar(cells_drawn, ax=ax, shrink=0.75, pad=0.02, label="CME (0 = all methods agree, 1 = all differ)")
    fig.savefig(dataset_out / "cme_multimodal.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
  else:
    print("no SpatialData given: CME map skipped, only cme_multimodal.csv written", flush=True)
  print(f"{len(cells)} cells, CME of the multimodal runs {summary}; output in {dataset_out}", flush=True)
