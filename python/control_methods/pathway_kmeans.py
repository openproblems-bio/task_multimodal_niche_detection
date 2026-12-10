"""Positive control for pathway_specificity: k-means in exactly the space that metric scores.

pathway_specificity ranks the cells on every Hallmark pathway score and averages, over pathways, the share of rank
variance explained by the niche types (epsilon^2 = between / total). After standardising every pathway's ranks to
unit variance, that average is 1 - within / total of the rank matrix, and k-means minimises exactly the within-niche
sum of squares. So this partition optimises the metric directly (up to k-means' local optima): the ceiling for
pathway_specificity, circular on purpose like neighbourhood_kmeans for niche_variance_explained. It ignores space, so
it should score low on metrics that reward spatial organisation.

The pathway scores come from the metric's own code and gene sets (python/metrics/pathway_specificity.py), so the two
cannot drift apart.

    python python/control_methods/pathway_kmeans.py \\
      --input resources_test/common/kidney_multimodal/kidney.crop.spatialdata.zarr \\
      --output output/python/kidney/pathway_kmeans/prediction.anndata.zarr
"""

import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "metrics"))
from pathway_specificity import GENE_SETS, pathway_scores, read_gmt  # noqa: E402

METHOD_ID = "pathway_kmeans"


def pathway_kmeans(S, n_niches, seed=0):
  """One label per cell, '1'..'n_niches': k-means on the pathway scores' ranks, each pathway scaled to unit variance."""
  R = rankdata(S, axis=0)
  sd = R.std(axis=0)
  Z = (R[:, sd > 0] - R[:, sd > 0].mean(axis=0)) / sd[sd > 0]
  labels = KMeans(n_clusters=n_niches, n_init=10, random_state=seed).fit_predict(Z)
  return (labels + 1).astype(str)


def main():
  import spatialdata as sd

  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--input", required=True, help="Dataset SpatialData zarr.")
  parser.add_argument("--output", required=True)
  parser.add_argument("--n_niches", type=int, default=10)
  parser.add_argument("--gene_sets", default=str(GENE_SETS), help="The metric's GMT file.")
  parser.add_argument("--min_genes", type=int, default=10, help="As in the metric.")
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()

  print("Reading input file", flush=True)
  dataset = sd.read_zarr(args.input, selection=("tables",))
  table = dataset.tables["table"]
  S, names = pathway_scores(table.layers["normalized"], table.var_names, read_gmt(args.gene_sets), args.min_genes)
  print(f"  {len(names)} pathways", flush=True)
  label_pred = pathway_kmeans(S, args.n_niches, args.seed)
  print(f"  niche sizes: {pd.Series(label_pred).value_counts().sort_index().tolist()}", flush=True)

  print("Writing output file", flush=True)
  output = ad.AnnData(
    obs={"label_pred": label_pred},
    uns={
      "dataset_id": table.uns.get("dataset_id", dataset.attrs.get("dataset_id", Path(args.input).parent.name)),
      "normalization_id": table.uns.get("normalization_id", ""),
      "method_id": METHOD_ID,
    },
  )
  output.obs_names = table.obs_names
  Path(args.output).parent.mkdir(parents=True, exist_ok=True)
  output.write_zarr(args.output)


if __name__ == "__main__":
  main()
