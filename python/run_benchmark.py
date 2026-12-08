"""Run the niche detection benchmark for SpatialLeiden (multiplex Leiden, GVE backend), on every dataset.

The method runs on both modalities together (their kNN graphs combined by WNN) and on each modality
alone (RNA only, protein only); every version is clustered jointly with a spatial neighbour graph.

This is the copy of run_benchmark.py for the spatialleiden_gve_wnn branch: it runs only that method,
so unlike the SEDR / scNiche benchmark it needs no h5ad export step (SpatialLeiden reads the
SpatialData itself) and only one conda env.

Every step is a separate script that reads and writes files, so that each one can be run (and
debugged) on its own:

- SpatialLeiden runs in spatialleiden_gve_wnn (envs/environment.spatialleiden_gve_wnn.yaml).

This script itself needs pandas, anndata (with zarr 3) and scikit-learn, which that env also has.
Run it from the root of the repository, after fetching the datasets (scripts/fetch_dataset.py):

    conda run -n spatialleiden_gve_wnn python python/run_benchmark.py

or, for some of the datasets only, name them:

    conda run -n spatialleiden_gve_wnn python python/run_benchmark.py greenwald2024_zh1007nec

Every dataset gets its own folder, output/python/<dataset_id>/, with each version's
<method_id>/prediction.anndata.zarr (method_id: spatialleiden_gve_wnn, spatialleiden_gve_wnn_rna,
spatialleiden_gve_wnn_protein) and niches.csv; output/python/agreement.csv has all datasets.

There is no niche metric yet, so instead of scoring the versions this compares them with each
other: how many niches each one finds and how large they are, and how well the niches of every two
versions agree (adjusted Rand index).
"""

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import pandas as pd
from sklearn.metrics import adjusted_rand_score

# dataset id -> its SpatialData, as scripts/fetch_dataset.py downloads it
DATASETS = {
  "kidney_multimodal": "resources_test/common/kidney_multimodal/kidney.crop.spatialdata.zarr",
  "greenwald2024_zh1007nec": "resources_test/common/greenwald2024_zh1007nec/greenwald2024_zh1007nec.spatialdata.zarr",
  "greenwald2024_zh8811bbulk": "resources_test/common/greenwald2024_zh8811bbulk/greenwald2024_zh8811bbulk.spatialdata.zarr",
}
# method id -> its script in python/methods/, the conda env it runs in, and its arguments.
# spatialleiden_gve_wnn: RNA and protein, their kNN graphs combined by WNN; *_rna, *_protein: that
# modality alone, so the expression layer is that modality's kNN graph and there is no WNN step
ENV = "spatialleiden_gve_wnn"
METHODS = {
  "spatialleiden_gve_wnn": ("spatialleiden_gve_wnn", ENV, {}),
  "spatialleiden_gve_wnn_rna": ("spatialleiden_gve_wnn", ENV, {"modalities": "rna"}),
  "spatialleiden_gve_wnn_protein": ("spatialleiden_gve_wnn", ENV, {"modalities": "protein"}),
}

datasets = sys.argv[1:] or list(DATASETS)
unknown = set(datasets) - set(DATASETS)
if unknown:
  sys.exit(f"Unknown datasets: {unknown}. Choose from {list(DATASETS)}.")
out = Path("output/python")

# one CPU thread unless set otherwise: with several, the results depend on how the threads split
# the sums (e.g. on how python was launched), which on small data changes the niches. It is also
# what makes the GVE backend of multiplex Leiden deterministic.
env = {"OMP_NUM_THREADS": "1"} | os.environ
# the template sets this on the docker image of every component: anndata then writes
# zarr v3 stores with sharded arrays, i.e. fewer, larger files
env |= {"ANNDATA_AUTO_SHARD_ZARR_V3": "1"}


def conda_python(env_name):
  """The python of a conda env.

  Not `conda run -n <env> python`: that runs the python of whichever env's bin comes first on PATH.
  """
  listing = subprocess.run(["conda", "env", "list", "--json"], check=True, capture_output=True, text=True)
  prefixes = [Path(prefix) for prefix in json.loads(listing.stdout)["envs"]]
  matches = [prefix for prefix in prefixes if prefix.name == env_name]
  if not matches:
    sys.exit(f"No conda env called {env_name}; see envs/ for how to create it")
  return str(matches[0] / "bin" / "python")


def run(python, script, **arguments):
  """Run one step of the benchmark, as `<python> python/<script> --name value ...`."""
  cmd = [f"python/{script}"]
  for name, value in arguments.items():
    cmd += [f"--{name}", str(value)]
  print(f"\n>> {python} {' '.join(cmd)}", flush=True)
  subprocess.run([python, *cmd], check=True, env=env)


pythons = {env_name: conda_python(env_name) for _, env_name, _ in METHODS.values()}

agreement = []
for dataset_id in datasets:
  dataset, dataset_out = DATASETS[dataset_id], out / dataset_id
  print(f"\n=== {dataset_id}", flush=True)

  for method_id, (script, env_name, arguments) in METHODS.items():
    run(
      pythons[env_name],
      f"methods/{script}.py",
      input=dataset,
      output=dataset_out / method_id / "prediction.anndata.zarr",
      **arguments,
    )

  # the niches of every version in one table: one row per cell, one column per version
  niches = pd.DataFrame({
    method_id: ad.read_zarr(dataset_out / method_id / "prediction.anndata.zarr").obs["label_pred"]
    for method_id in METHODS
  })
  if niches.isna().any().any():
    sys.exit(f"{dataset_id}: the versions predicted niches for different cells")
  niches.to_csv(dataset_out / "niches.csv")

  summary = pd.DataFrame({
    "n_niches": niches.nunique(),
    "smallest_niche": niches.apply(lambda labels: labels.value_counts().min()),
    "largest_niche": niches.apply(lambda labels: labels.value_counts().max()),
  })
  summary.index.name = "method_id"
  print(f"\n{dataset_id}, {len(niches)} cells:\n{summary.to_string()}", flush=True)

  agreement += [
    {"dataset_id": dataset_id, "method_a": a, "method_b": b, "ari": adjusted_rand_score(niches[a], niches[b])}
    for a, b in itertools.combinations(METHODS, 2)
  ]

# rows of datasets that this run left out are kept from earlier runs
agreement = pd.DataFrame(agreement)
if (out / "agreement.csv").exists():
  earlier = pd.read_csv(out / "agreement.csv")
  if "dataset_id" in earlier:
    agreement = pd.concat([earlier[~earlier["dataset_id"].isin(datasets)], agreement], ignore_index=True)
agreement.to_csv(out / "agreement.csv", index=False)
print(f"\n{agreement.pivot(index=['method_a', 'method_b'], columns='dataset_id', values='ari').round(2).to_string()}")
