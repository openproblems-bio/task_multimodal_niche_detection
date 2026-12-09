"""Baseline method (not a control): niche types = k-means on the cell coordinates, i.e. n_niches compact blobs.

Uses space but no molecules. Tissue is smooth in space, so blobs already look somewhat 'niche-like' and can beat
real methods (on kidney they score homogeneity 0.76, above every draft method). That is why this is a baseline shown
in the results, the bar a method must clear to show it uses the molecules at all, and not a negative control: a
negative control sets the 0 of the score scaling and should be beaten by every sensible method (random_labels does
that). It is the same partition that niche_variance_explained calibrates against, so it scores 0 there by
construction.

    python python/methods/spatial_blobs.py \\
      --input resources_test/common/kidney_multimodal/kidney.crop.spatialdata.zarr \\
      --output output/python/kidney/spatial_blobs/prediction.anndata.zarr
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

METHOD_ID = "spatial_blobs"


def spatial_blobs(coords, n_niches, seed=0):
  """One label per cell, '1'..'n_niches': k-means on the 2D coordinates (as blob_labels in niche_variance_explained)."""
  labels = KMeans(n_clusters=n_niches, n_init=3, random_state=seed).fit_predict(np.asarray(coords)[:, :2])
  return (labels + 1).astype(str)


def main():
  import spatialdata as sd

  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--input", required=True, help="Dataset SpatialData zarr.")
  parser.add_argument("--output", required=True)
  parser.add_argument("--n_niches", type=int, default=10)
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()

  print("Reading input file", flush=True)
  dataset = sd.read_zarr(args.input, selection=("tables",))
  table = dataset.tables["table"]
  label_pred = spatial_blobs(table.obsm["spatial"], args.n_niches, args.seed)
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
