"""Negative control: every cell gets a niche type drawn uniformly at random from 1..n_niches.

Knows nothing about the tissue: no molecules, no space. Every metric should score it at (or near) its floor.

    python python/control_methods/random_labels.py \\
      --input resources_test/common/kidney_multimodal/kidney.crop.spatialdata.zarr \\
      --output output/python/kidney/random_labels/prediction.anndata.zarr
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

METHOD_ID = "random_labels"


def random_labels(n_cells, n_niches, seed=0):
  """One label per cell, uniform over '1'..'n_niches'."""
  rng = np.random.default_rng(seed)
  return (rng.integers(n_niches, size=n_cells) + 1).astype(str)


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
  label_pred = random_labels(table.n_obs, args.n_niches, args.seed)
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
