"""Positive control: niche types = k-means on the neighbourhood profiles that niche_variance_explained scores.

Per modality, each cell's niche is the mean profile of its k nearest cells (itself included), on the same features
as niche_variance_explained ('normalized' layer, every feature scaled to unit variance, PCA to 50 components if
there are more). Every modality is rescaled to the same total variance (so 5,000 genes do not outweigh 15 proteins),
the modalities are concatenated, and k-means cuts them into n_niches types.

k-means minimises the within-niche sum of squares of the combined profiles, i.e. it maximises the sum of the per-modality
R^2 that niche_variance_explained is built on. That makes it a strong partition for that metric, circular on purpose
(as perfect_denoising is in spatial_denoising): it shows how high a score can get. It is not a strict ceiling for the
'_min' score: the metric takes the minimum of the blob-calibrated R^2 per modality, and k-means can stop in a local
optimum, so another partition (e.g. a different modality weighting) can score a bit higher and land above 1 after
scaling.

The features are computed exactly as in the metric (PCA seed 0, coordinates and cells from table 'table'), so the
control should be scored with the metric's default --modalities rna,protein; --seed only changes the k-means start.

    python python/control_methods/neighbourhood_kmeans.py \\
      --input resources_test/common/kidney_multimodal/kidney.crop.spatialdata.zarr \\
      --output output/python/kidney/neighbourhood_kmeans/prediction.anndata.zarr
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

METHOD_ID = "neighbourhood_kmeans"
# modality -> name of its table in the SpatialData
TABLES = {"rna": "table", "protein": "protein"}


def features(X, n_pcs, seed=0):
  """As in niche_variance_explained: unit variance per feature (constant ones dropped), PCA if more than n_pcs."""
  X = X.toarray() if sp.issparse(X) else np.asarray(X)
  X = X.astype(np.float64)
  sd = X.std(axis=0)
  X = (X[:, sd > 0] - X[:, sd > 0].mean(axis=0)) / sd[sd > 0]
  if X.shape[1] > n_pcs:
    X = PCA(n_components=n_pcs, random_state=seed).fit_transform(X)
  return X


def neighbourhood_mean(coords, X, k):
  """As in niche_variance_explained: mean of X over each cell's k nearest cells in space, the cell itself included."""
  idx = NearestNeighbors(n_neighbors=k).fit(coords).kneighbors(coords, return_distance=False)
  n = len(coords)
  A = sp.csr_matrix((np.full(n * k, 1 / k), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n))
  return A @ X


def neighbourhood_kmeans(coords, blocks, n_niches, k=15, seed=0):
  """One label per cell, '1'..'n_niches': k-means on the concatenated neighbourhood profiles of every modality.

  blocks: list of per-cell feature matrices (one per modality, rows = cells in the order of coords)."""
  profiles = []
  for X in blocks:
    Y = neighbourhood_mean(coords, X, k)
    Y = Y - Y.mean(axis=0)
    profiles.append(Y / np.sqrt((Y ** 2).sum(axis=1).mean()))  # total variance 1 per modality
  labels = KMeans(n_clusters=n_niches, n_init=10, random_state=seed).fit_predict(np.concatenate(profiles, axis=1))
  return (labels + 1).astype(str)


def cell_ids(table):
  """Cell id of every row: the table's instance_key column (spatialdata_attrs), else obs_names."""
  key = table.uns.get("spatialdata_attrs", {}).get("instance_key")
  return pd.Index(table.obs[key].astype(str) if key in table.obs else table.obs_names)


def main():
  import spatialdata as sd

  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--input", required=True, help="Dataset SpatialData zarr.")
  parser.add_argument("--output", required=True)
  parser.add_argument("--modalities", default="rna,protein", help="Comma-separated subset of: rna, protein.")
  parser.add_argument("--n_niches", type=int, default=10)
  parser.add_argument("--n_neighbors", type=int, default=15, help="Size of a cell's neighbourhood, itself included.")
  parser.add_argument("--n_pcs", type=int, default=50, help="PCs per modality, only if it has more features.")
  parser.add_argument("--seed", type=int, default=0, help="k-means seed.")
  args = parser.parse_args()

  print("Reading input file", flush=True)
  dataset = sd.read_zarr(args.input, selection=("tables",))
  table = dataset.tables["table"]
  coords = np.asarray(table.obsm["spatial"])[:, :2]
  ids = cell_ids(table)
  blocks = []
  for modality in args.modalities.split(","):
    other = dataset.tables[TABLES[modality]]
    rows = cell_ids(other).get_indexer(ids)  # match the modalities by cell id, not row order
    if (rows < 0).any():
      raise ValueError(f"{(rows < 0).sum()} cells are missing from table '{TABLES[modality]}'")
    blocks.append(features(other[rows].layers["normalized"], args.n_pcs, seed=0))  # as in the metric
    print(f"  {modality}: {blocks[-1].shape[1]} features", flush=True)

  print(f"k-means on the neighbourhood profiles ({args.n_neighbors} nearest cells)", flush=True)
  label_pred = neighbourhood_kmeans(coords, blocks, args.n_niches, args.n_neighbors, args.seed)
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
