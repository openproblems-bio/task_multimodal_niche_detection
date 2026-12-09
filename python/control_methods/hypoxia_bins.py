"""Positive control for hypoxia_explained: niches = the hypoxia score itself, cut into bins.

The ground-truth labels (pathology regions) are not the best partition for hypoxia: most spots are 'cellular
tumour', a region that holds a whole hypoxia gradient. This control reads the solution's hypoxia score and cuts it
into as many bins as there are ground-truth niche types ('unspecified' not counted). The cut points are those of
k-means on the score alone (natural breaks), which maximise the variance between bins: the best any partition
with that many niches can do on hypoxia_explained, up to k-means finding the optimum. Equal-size (quantile) bins
would not: with a small hypoxic core, a median split falls in the noise of the background.

--modality: rna or protein (that modality's score), or both (mean of the two z-scored scores).
On datasets without hypoxia scores it falls back to the ground-truth labels, so it never fails.

    python python/control_methods/hypoxia_bins.py --modality rna \\
      --input resources_test/common/greenwald2024_zh1007nec/greenwald2024_zh1007nec.spatialdata.zarr \\
      --output output/python/greenwald2024_zh1007nec/hypoxia_bins_rna/prediction.anndata.zarr
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

SCORES = {"rna": ["hypoxia_rna"], "protein": ["hypoxia_protein"], "both": ["hypoxia_rna", "hypoxia_protein"]}


def bins(obs, modality):
  """label_pred per spot: natural-break bins of the hypoxia score, or the ground-truth labels if it is absent."""
  truth = obs["spatial_domain"].astype(str)
  n_niches = truth[truth != "unspecified"].nunique()
  columns = SCORES[modality]
  if not all(column in obs for column in columns):
    print("  no hypoxia score: ground-truth labels instead", flush=True)
    return truth.to_numpy()
  z = obs[columns].astype(float)
  h = ((z - z.mean()) / z.std()).mean(axis=1)
  km = KMeans(n_clusters=n_niches, n_init=10, random_state=0).fit(h.to_numpy().reshape(-1, 1))
  # bins numbered from least to most hypoxic
  order = np.argsort(np.argsort(km.cluster_centers_.ravel()))
  return order[km.labels_].astype(str)


def main():
  import spatialdata as sd

  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--input", required=True, help="Dataset SpatialData zarr, with the solution's obs.")
  parser.add_argument("--output", required=True)
  parser.add_argument("--modality", choices=list(SCORES), default="both")
  args = parser.parse_args()
  method_id = f"hypoxia_bins_{args.modality}"

  print("Reading input file", flush=True)
  dataset = sd.read_zarr(args.input, selection=("tables",))
  table = dataset.tables["table"]
  label_pred = bins(table.obs, args.modality)
  print(f"  niche sizes: {pd.Series(label_pred).value_counts().sort_index().tolist()}", flush=True)

  print("Writing output file", flush=True)
  output = ad.AnnData(
    obs={"label_pred": label_pred},
    uns={
      "dataset_id": dataset.attrs.get("dataset_id", Path(args.input).parent.name),
      "normalization_id": "",
      "method_id": method_id,
    },
  )
  output.obs_names = table.obs_names
  Path(args.output).parent.mkdir(parents=True, exist_ok=True)
  output.write_zarr(args.output)


if __name__ == "__main__":
  main()
