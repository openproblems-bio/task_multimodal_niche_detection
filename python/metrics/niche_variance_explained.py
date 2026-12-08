"""Niche variance explained: are the neighbourhoods of cells with the same predicted niche alike, in every modality?

A niche is a cell plus the neighbouring cells that influence it. Per modality, each cell's niche is described by
the mean profile of its k nearest cells (itself included; features: the 'normalized' layer, every feature scaled to
unit variance, PCA to 50 components if there are more). Over the predicted niches:

    R^2 = 1 - W / T
    T = sum_i ||y_i - mean(y)||^2                 (total spread of the neighbourhood profiles)
    W = sum_c sum_{i in c} ||y_i - mean_c(y)||^2  (spread left inside each predicted niche)

Neighbourhood profiles are smooth in space, so any cut of the tissue into compact blobs already explains part of
the variance, and R^2 grows with the number of niches. The score is therefore calibrated against k-means on the
cell coordinates with the same number of niches:

    score = (R^2 - R^2_blobs) / (1 - R^2_blobs)     0 = no better than blobs, 1 = perfect, < 0 = worse than blobs

Scores: one per modality, and their minimum (niches must be consistent in every modality).
Design notes and results on RCC and tonsil: notes in the hackathon repo, niche_variance_explained.md.

Needs anndata, spatialdata and scikit-learn (e.g. envs/environment.metrics.yaml):

    python python/metrics/niche_variance_explained.py --prediction output/python/sedr/prediction.anndata.zarr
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

METRIC_ID = "niche_variance_explained"
# modality -> name of its table in the SpatialData
TABLES = {"rna": "table", "protein": "protein"}


def features(X, n_pcs, seed=0):
  """Per-cell features of one modality, the same for every method (our choice): every feature scaled to unit
  variance (constant features dropped), then PCA to n_pcs components if there are more features than that."""
  X = X.toarray() if sp.issparse(X) else np.asarray(X)
  X = X.astype(np.float64)
  sd = X.std(axis=0)
  X = (X[:, sd > 0] - X[:, sd > 0].mean(axis=0)) / sd[sd > 0]
  if X.shape[1] > n_pcs:
    X = PCA(n_components=n_pcs, random_state=seed).fit_transform(X)
  return X


def neighbourhood_mean(coords, X, k):
  """Mean of X over each cell's k nearest cells in space, the cell itself included."""
  idx = NearestNeighbors(n_neighbors=k).fit(coords).kneighbors(coords, return_distance=False)
  n = len(coords)
  A = sp.csr_matrix((np.full(n * k, 1 / k), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n))
  return A @ X


def variance_explained(Y, labels):
  """R^2 = 1 - within-niche sum of squares / total sum of squares."""
  codes = np.unique(np.asarray(labels), return_inverse=True)[1]
  total = ((Y - Y.mean(axis=0)) ** 2).sum()
  counts = np.bincount(codes)
  sums = np.zeros((counts.size, Y.shape[1]))
  np.add.at(sums, codes, Y)
  within = (Y ** 2).sum() - ((sums ** 2).sum(axis=1) / counts).sum()  # sum ||y||^2 - sum_c n_c ||mean_c||^2
  return float(1 - within / total)


def blob_labels(coords, n_niches, seed=0):
  """The reference partition: k-means on the cell coordinates, i.e. compact blobs that know nothing molecular."""
  return KMeans(n_clusters=n_niches, n_init=3, random_state=seed).fit_predict(coords)


def calibrated(r2, r2_blobs):
  return (r2 - r2_blobs) / (1 - r2_blobs)


def cell_ids(table):
  """Cell id of every row: the table's instance_key column (spatialdata_attrs), else obs_names."""
  key = table.uns.get("spatialdata_attrs", {}).get("instance_key")
  return pd.Index(table.obs[key].astype(str) if key in table.obs else table.obs_names)


def main():
  import spatialdata as sd

  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--input", default="resources_test/common/kidney_multimodal/kidney.crop.spatialdata.zarr")
  parser.add_argument("--prediction", required=True, help="AnnData zarr of a method, with obs 'label_pred'.")
  parser.add_argument("--output", default=None, help="Default: score_<metric>.h5ad next to the prediction.")
  parser.add_argument("--modalities", default="rna,protein", help="Comma-separated subset of: rna, protein. "
                      "The first one defines the cells and their coordinates.")
  parser.add_argument("--n_neighbors", type=int, default=15, help="Size of a cell's neighbourhood, itself included.")
  parser.add_argument("--n_pcs", type=int, default=50, help="PCs per modality, only if it has more features.")
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  modalities = args.modalities.split(",")
  output = Path(args.output or Path(args.prediction).parent / f"score_{METRIC_ID}.h5ad")

  print("Reading input files", flush=True)
  dataset = sd.read_zarr(args.input, selection=("tables",))
  prediction = ad.read_zarr(args.prediction)

  # the first modality's table defines the cells; the others are matched to it by cell id, not row order
  first = dataset.tables[TABLES[modalities[0]]]
  if len(prediction) != len(first) or not prediction.obs_names.isin(first.obs_names).all():
    raise ValueError(f"the prediction must have one row per cell of table '{TABLES[modalities[0]]}'")
  labels = prediction.obs["label_pred"].reindex(first.obs_names)
  if labels.isna().any():
    raise ValueError(f"{labels.isna().sum()} cells have no predicted niche")
  coords = np.asarray(first.obsm["spatial"])[:, :2]  # micrometres, 'global' coordinate system
  ids = cell_ids(first)

  print(f"Neighbourhood profiles ({args.n_neighbors} nearest cells)", flush=True)
  profiles = {}
  for modality in modalities:
    table = dataset.tables[TABLES[modality]]
    rows = cell_ids(table).get_indexer(ids)
    if (rows < 0).any():
      raise ValueError(f"{(rows < 0).sum()} cells are missing from table '{TABLES[modality]}'")
    X = features(table[rows].layers["normalized"], args.n_pcs, args.seed)
    profiles[modality] = neighbourhood_mean(coords, X, args.n_neighbors)

  n_niches = labels.nunique()
  blobs = blob_labels(coords, n_niches, args.seed)
  scores = {}
  for modality, Y in profiles.items():
    r2, r2_blobs = variance_explained(Y, labels.to_numpy()), variance_explained(Y, blobs)
    scores[f"{METRIC_ID}_{modality}"] = calibrated(r2, r2_blobs)
    print(f"  {modality}: R2 {r2:.3f}, blobs R2 {r2_blobs:.3f} ({n_niches} niches)", flush=True)
  scores[f"{METRIC_ID}_min"] = min(scores.values())
  for name, value in scores.items():
    print(f"  {name}: {value:.3f}", flush=True)

  print("Writing output file", flush=True)
  output.parent.mkdir(parents=True, exist_ok=True)
  ad.AnnData(uns={
    "dataset_id": prediction.uns["dataset_id"],
    "normalization_id": prediction.uns["normalization_id"],
    "method_id": prediction.uns["method_id"],
    "metric_ids": list(scores),
    "metric_values": list(scores.values()),
  }).write_h5ad(output)


if __name__ == "__main__":
  main()
