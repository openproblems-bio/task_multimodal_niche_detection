"""Run the niche detection benchmark on one dataset: both versions of SEDR and of scNiche.

Every step is a separate script that reads and writes files, so that each one can be run (and
debugged) on its own, with the python of its own conda env:

- SEDR runs in SEDR313 (envs/environment.SEDR313.yaml).
- scNiche runs in scniche312 (envs/environment.scniche312.yaml). That env pins numpy 1.x and so
  cannot read the zarr v3 SpatialData, so the dataset's tables are first exported to h5ad, in SEDR313.

This script itself needs pandas, anndata (with zarr 3) and scikit-learn. Run it from the root of the
repository, after fetching the dataset:

    uv run scripts/fetch_dataset.py
    conda run -n SEDR313 python python/run_benchmark.py

There is no niche metric yet, so instead of scoring the methods this compares them with each
other: how many niches each one finds and how large they are, and how well the niches of every two
methods agree (adjusted Rand index).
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

dataset = "resources_test/common/kidney_multimodal/kidney.crop.spatialdata.zarr"
out = Path("output/python")
out.mkdir(parents=True, exist_ok=True)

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


python_sedr = conda_python("SEDR313")
python_scniche = conda_python("scniche312")

# the SpatialData's tables as h5ad files, for scNiche
tables = out / "tables"
run(python_sedr, "data_processors/export_tables.py", input=dataset, output_dir=tables)

# method -> (the python it runs with, its input). *_combined: one PCA on the combined modalities;
# the others: one PCA per modality
methods = {
  "sedr": (python_sedr, dataset),
  "sedr_combined": (python_sedr, dataset),
  "scniche": (python_scniche, tables),
  "scniche_combined": (python_scniche, tables),
}

for method_id, (python, method_input) in methods.items():
  run(
    python,
    f"methods/{method_id}.py",
    input=method_input,
    output=out / method_id / "prediction.anndata.zarr",
  )

# the niches of every method in one table: one row per cell, one column per method
niches = pd.DataFrame({
  method_id: ad.read_zarr(out / method_id / "prediction.anndata.zarr").obs["label_pred"]
  for method_id in methods
})
if niches.isna().any().any():
  sys.exit("The methods predicted niches for different cells")
niches.to_csv(out / "niches.csv")

summary = pd.DataFrame({
  "n_niches": niches.nunique(),
  "smallest_niche": niches.apply(lambda labels: labels.value_counts().min()),
  "largest_niche": niches.apply(lambda labels: labels.value_counts().max()),
})
summary.index.name = "method_id"
print(f"\n{summary.to_string()}")

agreement = pd.DataFrame([
  {"method_a": a, "method_b": b, "ari": adjusted_rand_score(niches[a], niches[b])}
  for a, b in itertools.combinations(methods, 2)
])
agreement.to_csv(out / "agreement.csv", index=False)
print(f"\n{agreement.to_string(index=False)}")
