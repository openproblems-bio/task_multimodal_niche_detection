"""Positive control: niche types = the ground-truth spatial domains, passed through unchanged.

Only for datasets with a ground truth (obs 'spatial_domain' of the main table); it fails loudly on the others.
Unlabelled cells ('unannotated', 'unspecified', missing) keep a label of their own, so every cell has a niche type:
homogeneity ignores them, and it scores the true labels exactly 1. The number of niche types is the number of
domains (at most --n_niches); homogeneity accepts fewer niche types than --n_niches.

    python python/control_methods/true_labels.py \\
      --input resources_test/common/kidney_multimodal/kidney.crop.spatialdata.zarr \\
      --output output/python/kidney/true_labels/prediction.anndata.zarr
"""

import argparse
from pathlib import Path

import anndata as ad
import pandas as pd

METHOD_ID = "true_labels"
GROUND_TRUTH = "spatial_domain"


def true_labels(obs, n_niches):
  """The ground-truth domain of every cell as a string; missing domains become 'unannotated'."""
  if GROUND_TRUTH not in obs:
    raise ValueError(f"the dataset has no ground truth: obs '{GROUND_TRUTH}' is missing")
  labels = obs[GROUND_TRUTH].astype(object).where(obs[GROUND_TRUTH].notna(), "unannotated").astype(str)
  n = labels.nunique()
  if n > n_niches:
    raise ValueError(f"the ground truth has {n} labels, more than the {n_niches} niche types allowed")
  return labels.to_numpy()


def main():
  import spatialdata as sd

  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--input", required=True, help="Dataset SpatialData zarr, with obs 'spatial_domain'.")
  parser.add_argument("--output", required=True)
  parser.add_argument("--n_niches", type=int, default=10, help="Most niche types allowed.")
  args = parser.parse_args()

  print("Reading input file", flush=True)
  dataset = sd.read_zarr(args.input, selection=("tables",))
  table = dataset.tables["table"]
  label_pred = true_labels(table.obs, args.n_niches)
  print(f"  niche sizes: {pd.Series(label_pred).value_counts().sort_index().to_dict()}", flush=True)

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
