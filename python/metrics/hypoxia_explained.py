"""Hypoxia explained: do the predicted niches follow the tumour's hypoxia gradient? (glioblastoma datasets only)

In glioblastoma, low oxygen (hypoxia) organises the tissue into layers around necrosis (Greenwald et al. 2024,
Cell). The GBM datasets carry one hypoxia score per spot and modality in the solution's obs (absent where hypoxia
is not spatially structured in both modalities, see the dataset's attrs['hypoxia_source']):

    hypoxia_rna      MES-Hyp gene programme (49 genes, paper Table S2), scored on the RNA
    hypoxia_protein  mean of the NDRG1 and CA9 protein markers

Per modality, the share of the score's variance that lies between the predicted niches:

    R^2 = 1 - W / T
    T = sum_i (h_i - mean(h))^2                 (total spread of the hypoxia score)
    W = sum_c sum_{i in c} (h_i - mean_c(h))^2  (spread left inside each predicted niche)

Hypoxia is smooth in space, so any cut of the tissue into compact blobs already explains part of it, and R^2
grows with the number of niches. As in niche_variance_explained, the score is calibrated against k-means on the
spot coordinates with the same number of niches:

    score = (R^2 - R^2_blobs) / (1 - R^2_blobs)     0 = no better than blobs, 1 = perfect, < 0 = worse than blobs

Scores: one per modality, and their minimum. Datasets without hypoxia scores get NaN.
Positive control: python/control_methods/hypoxia_bins.py.

Needs anndata, spatialdata and scikit-learn (e.g. envs/environment.metrics.yaml):

    python python/metrics/hypoxia_explained.py \\
      --input resources_test/common/greenwald2024_zh1007nec/greenwald2024_zh1007nec.spatialdata.zarr \\
      --prediction output/python/greenwald2024_zh1007nec/sedr/prediction.anndata.zarr
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
from sklearn.cluster import KMeans

METRIC_ID = "hypoxia_explained"
# modality -> hypoxia score column in the solution's obs
SCORES = {"rna": "hypoxia_rna", "protein": "hypoxia_protein"}


def variance_explained(h, labels):
  """R^2 = 1 - within-niche sum of squares / total sum of squares, for one score."""
  codes = np.unique(np.asarray(labels), return_inverse=True)[1]
  counts = np.bincount(codes)
  sums = np.bincount(codes, weights=h)
  total = ((h - h.mean()) ** 2).sum()
  within = (h ** 2).sum() - (sums ** 2 / counts).sum()
  return float(1 - within / total)


def blob_labels(coords, n_niches, seed=0):
  """The reference partition: k-means on the spot coordinates, compact blobs that know nothing molecular."""
  return KMeans(n_clusters=n_niches, n_init=3, random_state=seed).fit_predict(coords)


def calibrated(r2, r2_blobs):
  return (r2 - r2_blobs) / (1 - r2_blobs)


def score(obs, coords, labels, seed=0):
  """{metric_id: value} per modality and their minimum; NaN where the dataset has no hypoxia score."""
  n_niches = len(np.unique(labels))
  blobs = blob_labels(coords, n_niches, seed) if n_niches > 1 else None
  scores = {}
  for modality, column in SCORES.items():
    if column not in obs or blobs is None:
      scores[f"{METRIC_ID}_{modality}"] = float("nan")
      continue
    h = obs[column].to_numpy(dtype=np.float64)
    r2, r2_blobs = variance_explained(h, labels), variance_explained(h, blobs)
    scores[f"{METRIC_ID}_{modality}"] = calibrated(r2, r2_blobs)
    print(f"  {modality}: R2 {r2:.3f}, blobs R2 {r2_blobs:.3f} ({n_niches} niches)", flush=True)
  scores[f"{METRIC_ID}_min"] = min(scores.values())  # NaN if any modality is NaN
  return scores


def main():
  import spatialdata as sd

  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--input", required=True, help="Dataset SpatialData zarr (GBM), with the hypoxia scores.")
  parser.add_argument("--prediction", required=True, help="AnnData zarr of a method, with obs 'label_pred'.")
  parser.add_argument("--output", default=None, help="Default: score_<metric>.h5ad next to the prediction.")
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  output = Path(args.output or Path(args.prediction).parent / f"score_{METRIC_ID}.h5ad")

  print("Reading input files", flush=True)
  dataset = sd.read_zarr(args.input, selection=("tables",))
  prediction = ad.read_zarr(args.prediction)

  table = dataset.tables["table"]
  if len(prediction) != len(table) or not prediction.obs_names.isin(table.obs_names).all():
    raise ValueError("the prediction must have one row per spot of table 'table'")
  labels = prediction.obs["label_pred"].reindex(table.obs_names)
  if labels.isna().any():
    raise ValueError(f"{labels.isna().sum()} spots have no predicted niche")
  coords = np.asarray(table.obsm["spatial"])[:, :2]
  if not any(column in table.obs for column in SCORES.values()):
    print("  no hypoxia scores in this dataset: scores are NaN", flush=True)

  scores = score(table.obs, coords, labels.astype(str).to_numpy(), args.seed)
  for name, value in scores.items():
    print(f"  {name}: {value:.3f}", flush=True)

  print("Writing output file", flush=True)
  output.parent.mkdir(parents=True, exist_ok=True)
  ad.AnnData(uns={
    "dataset_id": prediction.uns["dataset_id"],
    "normalization_id": prediction.uns.get("normalization_id", ""),
    "method_id": prediction.uns["method_id"],
    "metric_ids": list(scores),
    "metric_values": list(scores.values()),
  }).write_h5ad(output)


if __name__ == "__main__":
  main()
