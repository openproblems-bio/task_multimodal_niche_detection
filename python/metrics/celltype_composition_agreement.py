"""Cell-type composition agreement: do different methods find the same niches on one dataset?

If a niche is real, every method should find it, and with the same cell-type composition. Niche ids are arbitrary
(N1 of method A is not N1 of method B) and the number of niches may differ, so niches are compared by what they
contain, not by their name. Each niche with >= min_cells cells becomes its cell-type proportion vector p.

    sim(p, q)  = 1 - Hellinger(p, q)                         in [0, 1]; 1 = identical composition
    M(A->B)    = sum_i w_i * max_j sim(a_i, b_j)             each niche of A takes its best twin in B; w = cell share
    base(A)    = sum_i w_i * sim(a_i, slide)                 the score of "no niches" (whole slide = one niche)
    adj(A->B)  = clip((M - base) / (1 - base), 0, 1)
    agreement  = (adj(A->B) + adj(B->A)) / 2                 0 = no better than the slide average, 1 = same niches

Splits are not penalised (both halves of a niche find the same twin); merges are, by how different the merged
niches are. Per niche, adj = how well its best twin in the other method reproduces it ("found by the others?").

Floor: random patches of tissue already differ in composition, so 0 is not the chance level. Each method is also
scored against random-tile niches (square tiles of ~tile_cells cells, each given one of the method's k labels at
random; n_random seeds). Read the agreement relative to that floor. Needs cell coordinates (obsm['spatial']).

Context only (not in the score): ARI of the two label vectors, and the cell-overlap Jaccard of the main pair.
The score is blind to niche differences that do not show in cell types (e.g. protein state at the same mix).

Input: one AnnData per method (.h5ad or AnnData .zarr), the standard method output: obs 'cell_id' (else obs_names),
obs 'niche_id' (else 'label_pred'), and the cell type in obs (--celltype_col). The cell types may instead come
from --labels (h5ad / csv / parquet with cell_id and the cell-type column). All methods must be on one dataset.

Needs anndata, pandas, scikit-learn, matplotlib (envs/environment.metrics.yaml):

    python python/metrics/celltype_composition_agreement.py \\
      --predictions concat=out/concat/niches.h5ad swav_head=out/swav_head/niches.h5ad \\
      --output_dir output/celltype_composition_agreement/<dataset> --plots
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

METRIC_ID = "celltype_composition_agreement"
NICHE_COLS = ("niche_id", "label_pred")


# ----------------------------------------------------------------------------- core
def profiles(niche, cell_type, types, min_cells=30):
  """Cell-type proportions (niches x types) and sizes of the niches with >= min_cells cells; share of cells kept."""
  counts = pd.crosstab(pd.Series(niche, name="niche"), pd.Series(cell_type, name="cell_type"))
  counts = counts.reindex(columns=types, fill_value=0)
  n = counts.sum(axis=1)
  keep = n >= min_cells
  return counts[keep].div(n[keep], axis=0), n[keep], float(n[keep].sum() / len(niche))


def similarity(P, Q):
  """1 - Hellinger distance between every row of P and every row of Q (DataFrames of proportions)."""
  sp, sq = np.sqrt(P.to_numpy()), np.sqrt(Q.to_numpy())
  hellinger = np.linalg.norm(sp[:, None, :] - sq[None, :, :], axis=2) / np.sqrt(2)  # exact 0 for equal rows
  return pd.DataFrame(1 - np.clip(hellinger, 0, 1), index=P.index, columns=Q.index)


def direction(PA, nA, PB, slide):
  """A->B: size-weighted best-twin similarity M, its slide-average floor, adj, and a per-niche table."""
  w = (nA / nA.sum()).to_numpy()
  S = similarity(PA, PB)
  best = S.to_numpy().max(axis=1)
  floor = similarity(PA, slide).to_numpy()[:, 0]
  M, base = float(w @ best), float(w @ floor)
  adj = float(np.clip((M - base) / (1 - base), 0, 1)) if base < 1 else float("nan")
  with np.errstate(divide="ignore", invalid="ignore"):
    adj_i = np.clip((best - floor) / (1 - floor), 0, 1)
  per = pd.DataFrame({"niche": PA.index, "n_cells": nA.to_numpy(), "weight": w,
                      "best_twin": S.columns[S.to_numpy().argmax(axis=1)], "sim_best": best,
                      "sim_slide": floor, "adj": adj_i})
  return {"M": M, "base": base, "adj": adj}, per, S


def agreement(niche_a, niche_b, cell_type, min_cells=30):
  """Symmetric agreement of two label vectors on the same cells.
  Returns (summary dict, per-niche A->B, per-niche B->A, similarity matrix A x B)."""
  cell_type = np.asarray(cell_type).astype(str)
  types = sorted(np.unique(cell_type))
  slide = pd.Series(cell_type).value_counts(normalize=True).reindex(types, fill_value=0).to_frame("slide").T
  PA, nA, cov_a = profiles(niche_a, cell_type, types, min_cells)
  PB, nB, cov_b = profiles(niche_b, cell_type, types, min_cells)
  if len(PA) == 0 or len(PB) == 0:
    raise ValueError(f"no niche with >= {min_cells} cells in one of the two methods")
  ab, per_a, S = direction(PA, nA, PB, slide)
  ba, per_b, _ = direction(PB, nB, PA, slide)
  row = {"k_A": len(PA), "k_B": len(PB), "coverage_A": cov_a, "coverage_B": cov_b,
         "M_AB": ab["M"], "base_A": ab["base"], "adj_AB": ab["adj"],
         "M_BA": ba["M"], "base_B": ba["base"], "adj_BA": ba["adj"],
         "agreement": float(np.nanmean([ab["adj"], ba["adj"]])),
         "ARI": float(adjusted_rand_score(niche_a, niche_b))}
  return row, per_a, per_b, S


def random_tiles(coords, n_niches, tile_cells=100, seed=0):
  """Random-niche floor: square tiles of ~tile_cells cells, each tile given one of n_niches labels at random."""
  coords = np.asarray(coords, dtype=float)[:, :2]
  lo, hi = coords.min(axis=0), coords.max(axis=0)
  area = max(float(np.prod(hi - lo)), 1e-12)
  side = np.sqrt(area * tile_cells / len(coords))
  ij = np.floor((coords - lo) / side).astype(np.int64)
  tile = np.unique(ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1], return_inverse=True)[1]
  labels = np.random.default_rng(seed).integers(0, n_niches, tile.max() + 1)
  return np.char.add("R", labels[tile].astype(str))


def jaccard(niche_a, niche_b, rows, cols):
  """Cell-overlap Jaccard between niches of A (rows) and B (cols)."""
  ct = pd.crosstab(pd.Series(niche_a, name="A"), pd.Series(niche_b, name="B"))
  a, b = ct.sum(axis=1).to_numpy(), ct.sum(axis=0).to_numpy()
  J = ct / (a[:, None] + b[None, :] - ct)
  return J.reindex(index=rows, columns=cols, fill_value=0)


def score_all(niches, cell_type, coords=None, min_cells=30, n_random=5, tile_cells=100, seed=0):
  """All method pairs, plus each method vs random tiles (if coords).
  niches: {method: label array}, all aligned to cell_type. Returns (pairs, matrix, per_niche, floors)."""
  rows, per = [], []
  for a, b in combinations(niches, 2):
    r, pa, pb, _ = agreement(niches[a], niches[b], cell_type, min_cells)
    rows.append({"A": a, "B": b, **r})
    per += [pa.assign(method=a, other=b), pb.assign(method=b, other=a)]
  names = list(niches)
  matrix = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
  for r in rows:
    matrix.loc[r["A"], r["B"]] = matrix.loc[r["B"], r["A"]] = r["agreement"]
  floors = {}
  if coords is not None and n_random > 0:
    for m, lab in niches.items():
      k = len(np.unique(lab))
      vals = [agreement(lab, random_tiles(coords, k, tile_cells, seed + s), cell_type, min_cells)[0]["agreement"]
              for s in range(n_random)]
      floors[m] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if n_random > 1 else 0.0}
  pairs = pd.DataFrame(rows)
  if floors and len(pairs):
    pairs["floor"] = [(floors[a]["mean"] + floors[b]["mean"]) / 2 for a, b in zip(pairs.A, pairs.B)]
  per = pd.concat(per, ignore_index=True) if per else pd.DataFrame()
  return pairs, matrix, per, floors


# ----------------------------------------------------------------------------- input
def read_any(path):
  path = str(path)
  if path.endswith(".zarr"):
    return ad.read_zarr(path)
  if path.endswith((".csv", ".tsv")):
    return pd.read_csv(path, sep="\t" if path.endswith(".tsv") else ",")
  if path.endswith(".parquet"):
    return pd.read_parquet(path)
  return ad.read_h5ad(path)


def cell_ids(obs):
  return (obs["cell_id"] if "cell_id" in obs else pd.Series(obs.index, index=obs.index)).astype(str).to_numpy()


def load(predictions, celltype_col="cell_type", labels=None):
  """Align all methods on their shared cells. Returns (cell_ids, {method: niches}, cell_type, coords or None)."""
  adatas = {}
  for spec in predictions:
    name, path = spec.split("=", 1) if "=" in spec else (Path(spec).parent.name or Path(spec).stem, spec)
    adatas[name] = read_any(path)
  shared = None
  for name, a in adatas.items():
    ids = pd.Index(cell_ids(a.obs))
    if ids.has_duplicates:
      raise ValueError(f"{name}: duplicated cell ids")
    shared = ids if shared is None else shared.intersection(ids, sort=False)
  for name, a in adatas.items():
    if len(shared) < len(a):
      print(f"  {name}: {len(a) - len(shared)} of {len(a)} cells are not in every method and are left out", flush=True)
  if len(shared) == 0:
    raise ValueError("the methods share no cell ids: they must be run on the same dataset")

  niches, cell_type, coords = {}, None, None
  for name, a in adatas.items():
    obs = a.obs.set_axis(cell_ids(a.obs)).loc[shared]
    col = next((c for c in NICHE_COLS if c in obs), None)
    if col is None:
      raise ValueError(f"{name}: no niche column, expected one of {NICHE_COLS}")
    if obs[col].isna().any():
      raise ValueError(f"{name}: {obs[col].isna().sum()} cells have no niche")
    niches[name] = obs[col].astype(str).to_numpy()
    if celltype_col in obs:
      ct = obs[celltype_col].astype(str).to_numpy()
      if cell_type is None:
        cell_type = ct
      elif not (ct == cell_type).all():
        raise ValueError(f"{name}: obs['{celltype_col}'] differs from the other methods; use one --labels file")
    if coords is None and "spatial" in a.obsm:
      coords = np.asarray(a.obsm["spatial"])[pd.Index(cell_ids(a.obs)).get_indexer(shared)][:, :2]

  if labels is not None:  # an explicit label file wins
    lab = read_any(labels)
    tab = lab.obs.copy() if isinstance(lab, ad.AnnData) else lab
    tab.index = cell_ids(tab) if "cell_id" in tab else tab.index.astype(str)
    missing = ~shared.isin(tab.index)
    if missing.any():
      raise ValueError(f"--labels: {missing.sum()} of {len(shared)} cells have no cell type")
    cell_type = tab.loc[shared, celltype_col].astype(str).to_numpy()
    if coords is None:
      if isinstance(lab, ad.AnnData) and "spatial" in lab.obsm:
        coords = np.asarray(lab.obsm["spatial"])[tab.index.get_indexer(shared)][:, :2]
      elif {"x", "y"} <= set(tab.columns):
        coords = tab.loc[shared, ["x", "y"]].to_numpy(dtype=float)
  if cell_type is None:
    raise ValueError(f"no cell types: add obs['{celltype_col}'] to the predictions or pass --labels")
  return shared, niches, cell_type, coords


# ----------------------------------------------------------------------------- figures
INK, INK2 = "#1f1f1f", "#6b6b6b"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
          "#0e3d7e", "#8a5a00", "#5c5c5c", "#a0367a"]  # fixed order; rarer types beyond 12 are grey


def plots(out, niches, cell_type, matrix, pairs, per, floors, pair, reference, min_cells):
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  from matplotlib.colors import LinearSegmentedColormap

  blues = LinearSegmentedColormap.from_list(
    "blues", ["#f7fbff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
  plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                       "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

  def heat(ax, M, vmin=0.0, vmax=1.0):
    im = ax.imshow(M.to_numpy(dtype=float), cmap=blues, vmin=vmin, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(M.to_numpy(dtype=float)):
      if np.isfinite(v):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                color="white" if (v - vmin) / (vmax - vmin) > 0.55 else INK)
    ax.set_xticks(range(M.shape[1]), M.columns, rotation=45, ha="right")
    ax.set_yticks(range(M.shape[0]), M.index)
    ax.tick_params(length=0)
    for s in ax.spines.values():
      s.set_visible(False)
    return im

  # 1. methods x methods
  M = matrix.copy()
  if floors:
    M["random tiles"] = [floors[m]["mean"] for m in M.index]
  fig, ax = plt.subplots(figsize=(0.6 * M.shape[1] + 2.4, 0.5 * M.shape[0] + 1.6))
  im = heat(ax, M)
  if floors:
    ax.axvline(M.shape[1] - 1.5, color="white", lw=3)
  fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="agreement (0 = slide average, 1 = same niches)")
  ax.set_title(f"Cell-type composition agreement · niches ≥ {min_cells} cells"
               + ("\nlast column: each method vs random tiles (the floor)" if floors else ""),
               loc="left", color=INK, fontsize=9)
  fig.tight_layout()
  fig.savefig(out / "1_agreement_matrix.png", dpi=180)
  plt.close(fig)

  # 2. main pair: composition similarity, cell overlap, matched composition bars
  x, y = pair
  r, _, _, S = agreement(niches[x], niches[y], cell_type, min_cells)
  types = sorted(np.unique(cell_type))
  PA, nA, _ = profiles(niches[x], cell_type, types, min_cells)
  PB, nB, _ = profiles(niches[y], cell_type, types, min_cells)
  col_order = sorted(S.columns, key=lambda c: (S.index.get_loc(S[c].idxmax()), -S[c].max()))
  S = S[col_order]
  J = jaccard(niches[x], niches[y], S.index, S.columns)
  rlab = [f"{n} ({nA[n]})" for n in S.index]
  clab = [f"{n} ({nB[n]})" for n in S.columns]
  fig = plt.figure(figsize=(15, 5.2))
  gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.35)
  a1, a2, a3 = (fig.add_subplot(gs[i]) for i in range(3))
  lo = float(np.floor(S.to_numpy().min() * 10) / 10)
  im = heat(a1, S.set_axis(rlab).set_axis(clab, axis=1), vmin=min(lo, 0.9), vmax=1.0)
  for i, j in enumerate(S.to_numpy().argmax(axis=1)):
    a1.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#f47230", lw=2))
  for j, i in enumerate(S.to_numpy().argmax(axis=0)):
    a1.plot(j, i + 0.32, marker="^", ms=4, color="#f47230")
  a1.set_ylabel(f"{x} niches (cells)")
  a1.set_xlabel(f"{y} niches (cells)")
  a1.set_title("composition similarity (1 − Hellinger)\nbox = best twin of row, ▲ = best twin of column",
               loc="left", color=INK, fontsize=8)
  fig.colorbar(im, ax=a1, fraction=0.04, pad=0.02)
  im2 = heat(a2, J.set_axis(rlab).set_axis(clab, axis=1))
  a2.set_xlabel(f"{y} niches (cells)")
  a2.set_title("cell overlap (Jaccard), same order\ncheck: are composition twins the same cells?",
               loc="left", color=INK, fontsize=8)
  fig.colorbar(im2, ax=a2, fraction=0.04, pad=0.02)
  order = list(pd.Series(cell_type).value_counts().index)
  cols = {t: SERIES[i] if i < len(SERIES) else "#b4b4b4" for i, t in enumerate(order)}
  best, xs, ticks = S.idxmax(axis=1), 0.0, []
  for n in S.index:
    for k, (lab, row) in enumerate([(n, PA.loc[n]), (best[n], PB.loc[best[n]])]):
      bottom = 0.0
      for t in order:
        a3.bar(xs + k * 0.9, row[t], bottom=bottom, width=0.8, color=cols[t], edgecolor="white", linewidth=0.5)
        bottom += row[t]
      ticks.append((xs + k * 0.9, f"{(x if k == 0 else y)[:8]} {lab}"))
    a3.text(xs + 0.45, 1.02, f"{S.loc[n, best[n]]:.2f}", ha="center", fontsize=7, color=INK)
    xs += 2.4
  a3.set_xticks([t for t, _ in ticks], [lab for _, lab in ticks], rotation=90, fontsize=6.5)
  a3.set_ylim(0, 1.08)
  a3.set_ylabel("cell-type share")
  a3.set_title(f"each {x} niche next to its best {y} twin (number = similarity)", loc="left", color=INK, fontsize=8)
  a3.legend(handles=[matplotlib.patches.Patch(color=cols[t], label=t) for t in order],
            bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False, fontsize=6.5)
  fl = f" · random-tile floor {(floors[x]['mean'] + floors[y]['mean']) / 2:.2f}" if floors else ""
  fig.suptitle(f"{x} vs {y} · agreement {r['agreement']:.2f} ({x}→{y} {r['adj_AB']:.2f}, {y}→{x} {r['adj_BA']:.2f})"
               f"{fl} · ARI {r['ARI']:.2f}", x=0.01, ha="left", color=INK, fontsize=10)
  fig.savefig(out / "2_main_pair.png", dpi=180, bbox_inches="tight")
  plt.close(fig)

  # 3. per niche of the reference: found by the others?
  p = per[per.method == reference]
  T = p.pivot(index="niche", columns="other", values="adj")
  T = T[[c for c in matrix.columns if c in T.columns]]
  sizes = p.drop_duplicates("niche").set_index("niche").n_cells
  T.index = [f"{n} ({int(sizes[n])})" for n in T.index]
  fig, ax = plt.subplots(figsize=(0.6 * T.shape[1] + 2.5, 0.42 * T.shape[0] + 1.8))
  im = heat(ax, T)
  fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="per-niche adj (0 = slide average, 1 = exact twin)")
  ax.set_ylabel(f"{reference} niches (cells)")
  ax.set_title(f"Is each {reference} niche found by the other methods?", loc="left", color=INK, fontsize=9)
  fig.tight_layout()
  fig.savefig(out / "3_per_niche.png", dpi=180)
  plt.close(fig)


# ----------------------------------------------------------------------------- run
def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--predictions", nargs="+", required=True,
                      help="name=path per method (.h5ad or AnnData .zarr; obs cell_id, niche_id or label_pred).")
  parser.add_argument("--output_dir", required=True)
  parser.add_argument("--celltype_col", default="cell_type", help="Cell-type column in obs or in --labels.")
  parser.add_argument("--labels", default=None, help="Optional cell-type file (h5ad/csv/parquet) with cell_id.")
  parser.add_argument("--min_cells", type=int, default=30, help="Smaller niches are left out (noisy compositions).")
  parser.add_argument("--n_random", type=int, default=5, help="Random-tile seeds for the floor (0 = no floor).")
  parser.add_argument("--tile_cells", type=int, default=100, help="Cells per random tile.")
  parser.add_argument("--pair", nargs=2, default=None, help="Main pair for figure 2 (default: first two methods).")
  parser.add_argument("--plots", action="store_true", help="Write the three figures.")
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  out = Path(args.output_dir)
  out.mkdir(parents=True, exist_ok=True)

  print("Reading input files", flush=True)
  cells, niches, cell_type, coords = load(args.predictions, args.celltype_col, args.labels)
  if len(niches) < 2:
    raise ValueError("give at least two methods")
  if coords is None:
    print("  no coordinates (obsm['spatial'] or x/y in --labels): no random-tile floor", flush=True)
  print(f"  {len(niches)} methods, {len(cells)} shared cells, {len(np.unique(cell_type))} cell types", flush=True)

  print("Computing agreement", flush=True)
  pairs, matrix, per, floors = score_all(niches, cell_type, coords, args.min_cells, args.n_random,
                                         args.tile_cells, args.seed)
  pairs.to_csv(out / "pairs.csv", index=False)
  matrix.to_csv(out / "pairwise.csv")
  per.to_csv(out / "per_niche.csv", index=False)
  pair = args.pair or list(niches)[:2]
  summary = {"metric_id": METRIC_ID, "n_cells": len(cells), "min_cells": args.min_cells,
             "cell_types": sorted(np.unique(cell_type).tolist()), "methods": list(niches),
             "random_tile_floor": floors, "tile_cells": args.tile_cells, "n_random": args.n_random,
             "agreement": {f"{r.A}__{r.B}": r.agreement for r in pairs.itertuples()}}
  (out / "summary.json").write_text(json.dumps(summary, indent=2))
  with pd.option_context("display.width", 200, "display.precision", 3):
    print(matrix)
  for m, f in floors.items():
    print(f"  {m} vs random tiles: {f['mean']:.3f} ± {f['sd']:.3f}", flush=True)

  if args.plots:
    print("Plotting", flush=True)
    plots(out, niches, cell_type, matrix, pairs, per, floors, pair, pair[0], args.min_cells)
  print(f"Done: {out}", flush=True)


if __name__ == "__main__":
  main()
