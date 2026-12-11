"""Run the niche detection benchmark for SpatialGlue, on every dataset.

SpatialGlue runs on RNA and protein together; it has no single-modality version.

This is the copy of run_benchmark.py for SpatialGlue: it runs only that method, so unlike the SEDR / scNiche
benchmark it needs no h5ad export step (SpatialGlue reads the SpatialData itself) and only one conda env.

Every step is a separate script that reads and writes files, so that each one can be run (and debugged) on its own:

- SpatialGlue runs in spatialglue (envs/environment.spatialglue.yaml).

This script itself needs pandas, anndata (with zarr 3) and scikit-learn, which that env also has. Run it from the
root of the repository, after fetching the datasets (scripts/fetch_dataset.py):

    conda run -n spatialglue python python/run_benchmark_spatialglue.py

or, for some of the datasets only, name them:

    conda run -n spatialglue python python/run_benchmark_spatialglue.py spatialglue_sim

Every dataset gets its own folder, output/python/<dataset_id>/, with spatialglue/prediction.anndata.zarr. The niches
are added to that folder's niches.csv, next to those of the other methods (run_benchmark.py,
run_benchmark_spatialleiden.py; the column of an earlier run of SpatialGlue is replaced), and the adjusted Rand index
of SpatialGlue with every other column of niches.csv is added to output/python/agreement.csv (rows of earlier runs
that involve SpatialGlue are replaced, the others are kept). With no other method in niches.csv there is nothing to
compare with yet.

There is no niche metric yet, so instead of scoring the method this compares it with the others: how many niches it
finds and how large they are, and how well its niches agree with those of every other method (adjusted Rand index).
"""

import contextlib
import fcntl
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
  "spatialglue_sim": "resources_test/common/spatialglue_sim/spatialglue_sim.spatialdata.zarr",
  "kidney_multimodal_full": "resources_test/common/kidney_multimodal_full/kidney.spatialdata.zarr",
  "spamosaic_lymph_node_s1": "resources_test/common/spamosaic_lymph_node_s1/spamosaic_human_lymph_node_s1.spatialdata.zarr",
  "spamosaic_lymph_node_s2": "resources_test/common/spamosaic_lymph_node_s2/spamosaic_human_lymph_node_s2.spatialdata.zarr",
  "spamosaic_lymph_node_s3": "resources_test/common/spamosaic_lymph_node_s3/spamosaic_human_lymph_node_s3.spatialdata.zarr",
  "lung_multimodal": "resources_test/common/lung_multimodal/lung_multimodal.spatialdata.zarr",
  "xenium_crc_crop_01": "resources_test/common/xenium_crc_crop_01/xenium_multimodal_crc_crop_01.spatialdata.zarr",
  "xenium_gbm_crop_01": "resources_test/common/xenium_gbm_crop_01/xenium_multimodal_gbm_crop_01.spatialdata.zarr",
  # not in LaminDB: made by scripts/import_xenium_maldi.py; its 'protein' table is the MALDI, put on the cells
  "xenium_maldi_mouse_brain": "resources_test/common/xenium_maldi_mouse_brain/xenium_maldi_mouse_brain.spatialdata.zarr",
}
# method id -> its script in python/methods/, the conda env it runs in, and its arguments.
METHODS = {
  "spatialglue": ("spatialglue", "spatialglue", {}),
}

datasets = sys.argv[1:] or list(DATASETS)
unknown = set(datasets) - set(DATASETS)
if unknown:
  sys.exit(f"Unknown datasets: {unknown}. Choose from {list(DATASETS)}.")
out = Path("output/python")

# one CPU thread unless set otherwise: with several, the results depend on how the threads split
# the sums (e.g. on how python was launched), which on small data changes the niches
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


@contextlib.contextmanager
def merge_lock():
  """An exclusive lock while niches.csv or agreement.csv is read and written again: the runners of all methods add
  to the same files, and may run at the same time."""
  out.mkdir(parents=True, exist_ok=True)
  with open(out / ".merge.lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    yield


pythons = {env_name: conda_python(env_name) for _, env_name, _ in METHODS.values()}

agreement, restarted = [], []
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

  # the niches of every method in one table: one row per cell, one column per method, as strings (as niches.csv is read
  # back)
  ours = pd.DataFrame({
    method_id: ad.read_zarr(dataset_out / method_id / "prediction.anndata.zarr").obs["label_pred"].astype(str)
    for method_id in METHODS
  })
  if ours.isna().any().any():
    sys.exit(f"{dataset_id}: the methods predicted niches for different cells")

  summary = pd.DataFrame({
    "n_niches": ours.nunique(),
    "smallest_niche": ours.apply(lambda labels: labels.value_counts().min()),
    "largest_niche": ours.apply(lambda labels: labels.value_counts().max()),
  })
  summary.index.name = "method_id"
  print(f"\n{dataset_id}, {len(ours)} cells:\n{summary.to_string()}", flush=True)

  # add them to the niches of the other methods in niches.csv, which the runners of all methods write to, replacing the
  # columns of an earlier run
  with merge_lock():
    niches_csv = dataset_out / "niches.csv"
    niches = pd.read_csv(niches_csv, dtype=str, index_col=0) if niches_csv.exists() else pd.DataFrame(index=ours.index)
    if set(niches.index) != set(ours.index):
      print(f"WARNING: {niches_csv} has the niches of other cells (of an older version of the dataset?): it is started "
            "anew, and the other methods have to be run again on this dataset", flush=True)
      niches = pd.DataFrame(index=ours.index)
      restarted.append(dataset_id)
    niches = niches.drop(columns=[m for m in METHODS if m in niches]).join(ours)
    niches.to_csv(niches_csv)

  agreement += [
    {"dataset_id": dataset_id, "method_a": a, "method_b": b, "ari": adjusted_rand_score(niches[a], niches[b])}
    for a, b in itertools.combinations(niches.columns, 2)
    if a in METHODS or b in METHODS
  ]

# rows of earlier runs are kept, except those of these methods on the datasets of this run (and all of those of a
# dataset whose niches.csv was started anew)
agreement = pd.DataFrame(agreement, columns=["dataset_id", "method_a", "method_b", "ari"])
ours_in = lambda table: table["method_a"].isin(METHODS) | table["method_b"].isin(METHODS)
with merge_lock():
  if (out / "agreement.csv").exists():
    earlier = pd.read_csv(out / "agreement.csv")
    if "dataset_id" in earlier:
      replaced = (earlier["dataset_id"].isin(datasets) & ours_in(earlier)) | earlier["dataset_id"].isin(restarted)
      agreement = pd.concat([earlier[~replaced], agreement], ignore_index=True)
  agreement.to_csv(out / "agreement.csv", index=False)

printed = agreement[agreement["dataset_id"].isin(datasets) & ours_in(agreement)]
if printed.empty:
  print("\nNo other method in niches.csv yet to compare with.")
else:
  print(f"\n{printed.pivot(index=['method_a', 'method_b'], columns='dataset_id', values='ari').round(2).to_string()}")