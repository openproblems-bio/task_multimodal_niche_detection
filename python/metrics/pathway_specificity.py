"""Pathway specificity: do the predicted niche types differ in their biological programs?

1. Pathway score per cell (RNA): the mean of the pathway's genes, every gene scaled to unit variance, minus the cell's
   mean over all gene-set genes (so a region where every gene is higher does not light up every pathway).
2. Per pathway, rank eta^2: the share of the variance of the cells' score ranks that the niche types explain
   (Kruskal-Wallis H / (n - 1); called epsilon^2 in the effect-size literature, and equal to the eta^2 of a one-way
   ANOVA on the ranks). 0 = the pathway looks the same in every niche type; it approaches 1 when the niche types
   separate its activity perfectly (with K equal-sized niche types the maximum is 1 - 1/K^2, 0.99 for K = 10).
3. Score = mean of eta^2 over the pathways.

Why this rank effect size: it needs no threshold and no significance test (no p-value cut-off, no AUROC cut-off);
it does not grow with the number of cells; tiny niche types weigh little (they explain little variance); merging two
niche types that run different programs lowers it, and splitting a niche type at random gains nothing. Ranks make
it robust to outliers and the same on every platform.

No calibration inside the metric: it is rescaled between the control methods like every other metric. It is circular
for methods that cluster on RNA (k-means on RNA alone scores near the top): other metrics have to reward spatial
organisation.

Gene sets: the 50 MSigDB Hallmark gene sets, release 2025.1.Hs (gene_sets/h.all.v2025.1.Hs.symbols.gmt, from
https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2025.1.Hs/), matched by gene symbol; a pathway is used if
at least --min_genes of its genes are measured (the one parameter). KEGG is not used: its terms are not open.
Licence: CC BY 4.0 (https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp). Please cite Subramanian, Tamayo et al.
(2005) PNAS 102:15545 and Liberzon et al. (2015) Cell Systems 1:417.

    python python/metrics/pathway_specificity.py --input <dataset>.spatialdata.zarr \\
      --prediction output/python/<dataset>/<method>/prediction.anndata.zarr
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata

METRIC_ID = "pathway_specificity"
GENE_SETS = Path(__file__).parent / "gene_sets" / "h.all.v2025.1.Hs.symbols.gmt"


def read_gmt(path):
  """{gene set name: list of genes} from a GMT file (name, description, genes; tab-separated)."""
  sets = {}
  for line in open(path):
    fields = line.rstrip("\n").split("\t")
    sets[fields[0]] = [g for g in fields[2:] if g]
  return sets


def pathway_scores(X, genes, gene_sets, min_genes=10):
  """Cells x pathways: mean of the pathway's z-scored genes minus the cell's mean over all gene-set genes."""
  genes = pd.Index(genes)
  needed = sorted({g for members in gene_sets.values() for g in members} & set(genes))
  X = X[:, genes.get_indexer(needed)]
  X = X.toarray() if sp.issparse(X) else np.asarray(X)
  X = X.astype(np.float64)
  sd = X.std(axis=0)
  keep = sd > 0
  X = (X[:, keep] - X[:, keep].mean(axis=0)) / sd[keep]
  X -= X.mean(axis=1, keepdims=True)  # background correction
  measured = pd.Index(needed)[keep]
  names, columns = [], []
  for name, members in gene_sets.items():
    idx = measured.get_indexer(pd.Index(members).intersection(measured))
    if len(idx) >= min_genes:
      names.append(name)
      columns.append(X[:, idx].mean(axis=1))
  if not names:
    raise ValueError(f"no gene set has {min_genes} or more genes measured in this dataset")
  return np.column_stack(columns), names


def rank_stats(S, labels):
  """Ranks of every pathway score over the cells, summed per niche type: (rank sums: niche types x pathways, niche
  types, cells per niche type, total sum of squares of the ranks per pathway). Ties get average ranks."""
  types, codes = np.unique(np.asarray(labels), return_inverse=True)
  if len(types) < 2:
    raise ValueError("the prediction has a single niche type")
  ranks = rankdata(S, axis=0)
  rank_sums = np.zeros((len(types), S.shape[1]))
  np.add.at(rank_sums, codes, ranks)
  total = ((ranks - (len(codes) + 1) / 2) ** 2).sum(axis=0)
  return rank_sums, types, np.bincount(codes).astype(float), total


def eta_squared(rank_sums, sizes, total):
  """Per pathway: between-niche sum of squares of the ranks / total sum of squares (= Kruskal-Wallis H / (n - 1))."""
  n = sizes.sum()
  between = (rank_sums ** 2 / sizes[:, None]).sum(axis=0) - n * ((n + 1) / 2) ** 2
  return between / total


def auroc(rank_sums, sizes):
  """One-vs-rest AUROC per niche type and pathway (Mann-Whitney U / (n_in n_out)), to report the programs."""
  n1, n0 = sizes[:, None], sizes.sum() - sizes[:, None]
  return (rank_sums - n1 * (n1 + 1) / 2) / (n1 * n0)


def pathway_specificity(S, labels):
  """Mean over pathways of rank eta^2."""
  rank_sums, _, sizes, total = rank_stats(S, labels)
  return float(eta_squared(rank_sums, sizes, total).mean())


def main():
  import spatialdata as sd

  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--input", required=True, help="Dataset SpatialData zarr.")
  parser.add_argument("--prediction", required=True, help="AnnData zarr of a method, with obs 'label_pred'.")
  parser.add_argument("--output", default=None, help="Default: score_<metric>.h5ad next to the prediction.")
  parser.add_argument("--table", default="table", help="The RNA table (layer 'normalized', gene symbols).")
  parser.add_argument("--gene_sets", default=str(GENE_SETS), help="GMT file of gene sets (gene symbols).")
  parser.add_argument("--min_genes", type=int, default=10, help="Least measured genes for a pathway to be used.")
  args = parser.parse_args()
  output = Path(args.output or Path(args.prediction).parent / f"score_{METRIC_ID}.h5ad")

  print("Reading input files", flush=True)
  table = sd.read_zarr(args.input, selection=("tables",)).tables[args.table]
  prediction = ad.read_zarr(args.prediction)
  if len(prediction) != len(table) or not prediction.obs_names.isin(table.obs_names).all():
    raise ValueError(f"the prediction must have one row per cell of table '{args.table}'")
  labels = prediction.obs["label_pred"].reindex(table.obs_names)
  if labels.isna().any():
    raise ValueError(f"{labels.isna().sum()} cells have no predicted niche")
  labels = labels.astype(str).to_numpy()

  print("Computing pathway specificity", flush=True)
  S, names = pathway_scores(table.layers["normalized"], table.var_names, read_gmt(args.gene_sets), args.min_genes)
  score = pathway_specificity(S, labels)
  # the strongest programs per niche type (one-vs-rest AUROC), to check the biology
  rank_sums, types, sizes, _ = rank_stats(S, labels)
  A = auroc(rank_sums, sizes)
  short = [n.removeprefix("HALLMARK_") for n in names]
  for k, t in enumerate(types):
    order = np.argsort(A[k])
    up = ", ".join(f"{short[j]} {A[k, j]:.2f}" for j in order[::-1][:3])
    down = ", ".join(f"{short[j]} {A[k, j]:.2f}" for j in order[:3])
    print(f"  niche {t} ({sizes[k] / sizes.sum():.0%}): up {up} | down {down}", flush=True)
  print(f"  {len(names)} pathways; {METRIC_ID}: {score:.3f}", flush=True)

  print("Writing output file", flush=True)
  output.parent.mkdir(parents=True, exist_ok=True)
  ad.AnnData(uns={
    "dataset_id": prediction.uns.get("dataset_id", ""),
    "normalization_id": prediction.uns.get("normalization_id", ""),
    "method_id": prediction.uns.get("method_id", ""),
    "metric_ids": [METRIC_ID],
    "metric_values": [score],
  }).write_h5ad(output)
  return score


if __name__ == "__main__":
  main()
