"""Run the niche detection benchmark: every version of SEDR and of scNiche, on every dataset.

Each method runs on both modalities together, in two versions (one PCA per modality, and one PCA on
the combined features), and on each modality alone (RNA only, protein only).

Every step is a separate script that reads and writes files, so that each one can be run (and
debugged) on its own, with the python of its own conda env:

- SEDR runs in SEDR313 (envs/environment.SEDR313.yaml).
- scNiche runs in scniche312 (envs/environment.scniche312.yaml). That env pins numpy 1.x and so
  cannot read the zarr v3 SpatialData, so the dataset's tables are first exported to h5ad, in SEDR313.

This script itself needs pandas, anndata (with zarr 3) and scikit-learn. Run it from the root of the
repository, after fetching the datasets (scripts/fetch_dataset.py):

    conda run -n SEDR313 python python/run_benchmark.py

or, for some of the datasets only, name them:

    conda run -n SEDR313 python python/run_benchmark.py greenwald2024_zh1007nec

Every dataset gets its own folder, output/python/<dataset_id>/, with each method's
<method_id>/prediction.anndata.zarr (method_id: sedr, sedr_combined, sedr_rna, sedr_protein, and
the same for scniche). The niches of every method are added to that folder's niches.csv, next to those of
SpatialLeiden and nemo (run_benchmark_spatialleiden.py, run_benchmark_nemo.py; the columns of an earlier
run of these methods are replaced), and the adjusted Rand index of every one of these methods with every
other column of niches.csv is added to output/python/agreement.csv (rows of earlier runs that involve
these methods are replaced, the others are kept).

kidney_multimodal_full has 465,228 cells, about 120 times as many as the crop: name the datasets to
leave it out.

There is no niche metric yet, so instead of scoring the methods this compares them with each
other: how many niches each one finds and how large they are, and how well the niches of every two
methods agree (adjusted Rand index).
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
# sedr, scniche: RNA and protein, one PCA per modality; *_combined: RNA and protein, one PCA on the
# combined features; *_rna, *_protein: that modality alone
METHODS = {
  "sedr": ("sedr", "SEDR313", {}),
  "sedr_combined": ("sedr_combined", "SEDR313", {}),
  "sedr_rna": ("sedr_single_modality", "SEDR313", {"modality": "rna"}),
  "sedr_protein": ("sedr_single_modality", "SEDR313", {"modality": "protein"}),
  "scniche": ("scniche", "scniche312", {}),
  "scniche_combined": ("scniche_combined", "scniche312", {}),
  "scniche_rna": ("scniche_single_modality", "scniche312", {"modality": "rna"}),
  "scniche_protein": ("scniche_single_modality", "scniche312", {"modality": "protein"}),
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
# zarr v3 stores with sharded arrays, i.e. fewer, larger files. DGLBACKEND tells dgl, which
# scNiche is built on, to use torch.
env |= {"ANNDATA_AUTO_SHARD_ZARR_V3": "1", "DGLBACKEND": "pytorch"}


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

  # the SpatialData's tables as h5ad files, for scNiche, which reads them instead of the SpatialData
  tables = dataset_out / "tables"
  run(pythons["SEDR313"], "data_processors/export_tables.py", input=dataset, output_dir=tables)

  for method_id, (script, env_name, arguments) in METHODS.items():
    run(
      pythons[env_name],
      f"methods/{script}.py",
      input=tables if script.startswith("scniche") else dataset,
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

  # add them to the niches of the other methods in niches.csv, which run_benchmark.py,
  # run_benchmark_spatialleiden.py, run_benchmark_nemo.py and run_benchmark_controls.py all write to, replacing the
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
agreement = pd.DataFrame(agreement)
ours_in = lambda table: table["method_a"].isin(METHODS) | table["method_b"].isin(METHODS)
with merge_lock():
  if (out / "agreement.csv").exists():
    earlier = pd.read_csv(out / "agreement.csv")
    if "dataset_id" in earlier:
      replaced = (earlier["dataset_id"].isin(datasets) & ours_in(earlier)) | earlier["dataset_id"].isin(restarted)
      agreement = pd.concat([earlier[~replaced], agreement], ignore_index=True)
  agreement.to_csv(out / "agreement.csv", index=False)

printed = agreement[agreement["dataset_id"].isin(datasets) & ours_in(agreement)]
print(f"\n{printed.pivot(index=['method_a', 'method_b'], columns='dataset_id', values='ari').round(2).to_string()}")
