"""Download the datasets from LaminDB to resources_test/common/<dataset_id>/, where process_dataset picks them up.

A dataset that is already there is replaced, so running the script again also updates a dataset
to the version pinned in DATASETS.

A dataset whose tables or ground truth are named differently from the others is renamed on the
way (see RENAME), so that every dataset has its RNA in the table 'table', its protein in the table
'protein' and its ground truth in table.obs['spatial_domain'], which is what the methods and
scripts/visualise_results/plot_niches.qmd read.

Run from the root of the repository, so that lamindb connects to the instance in
`.lamin/current_instance`, with a python that has lamindb and spatialdata:

    conda activate lamin
    python scripts/fetch_dataset.py

or, for some of the datasets only, name them:

    python scripts/fetch_dataset.py spatialglue_sim
"""

import shutil
import sys
from pathlib import Path

import lamindb as ln
import spatialdata as sd

ln.connect("openproblems-bio/openproblems-staging")

# dataset id -> (artifact uid, file name). The full uid pins one version; its first 16 characters
# alone would get whichever version is the latest
DATASETS = {
  "kidney_multimodal": ("Bt2CAJ8H4ZpqR6tE0003", "kidney.crop.spatialdata.zarr"),
  "greenwald2024_zh1007nec": ("V2jdJjT5qjg7nYSF0001", "greenwald2024_zh1007nec.spatialdata.zarr"),
  "greenwald2024_zh8811bbulk": ("1lyGqrGnCyfpPgey0000", "greenwald2024_zh8811bbulk.spatialdata.zarr"),
  # simulated RNA + protein (ADT) spots with 5 domains, from SpatialGlue (Long et al. 2024)
  "spatialglue_sim": ("POOok19WJE97R4Kn0000", "spatialglue_sim.spatialdata.zarr"),
}
# dataset id -> its table names as in LaminDB -> as the methods read them, and the obs column of its
# ground truth, which is copied to obs['spatial_domain'] (as strings) in every table
RENAME = {
  "spatialglue_sim": {"tables": {"RNA": "table", "ADT": "protein"}, "ground_truth": "groundtruth"},
}

datasets = sys.argv[1:] or list(DATASETS)
unknown = set(datasets) - set(DATASETS)
if unknown:
  sys.exit(f"Unknown datasets: {unknown}. Choose from {list(DATASETS)}.")

for dataset_id in datasets:
  uid, filename = DATASETS[dataset_id]
  artifact = ln.Artifact.get(uid)
  dest = Path("resources_test/common") / dataset_id / filename
  print(f"{dataset_id} ({artifact.uid}): {artifact.description}")

  # download to the lamindb cache, then copy to where process_dataset expects it. The cache keeps
  # every version of a dataset in the same folder, and downloading a new version over an older one
  # leaves the older one's files and folders behind (and fails where a file of the new version has
  # the name of a folder of the old one): so the cached copy is removed first
  cached = ln.setup.settings.paths.cloud_to_local_no_update(artifact.path)
  if cached.exists():
    shutil.rmtree(cached)
  # is_run_input=False: only read, don't record this download in the instance
  path = artifact.cache(is_run_input=False)
  # remove an older copy first: copying over it would keep the files the new version no longer has
  if dest.exists():
    shutil.rmtree(dest)
  if dataset_id not in RENAME:
    shutil.copytree(path, dest)
    print(f"Copied to {dest}")
    continue

  rename = RENAME[dataset_id]
  sdata = sd.read_zarr(path)
  for old, new in rename["tables"].items():
    table = sdata.tables[old]
    del sdata.tables[old]
    table.obs["spatial_domain"] = table.obs[rename["ground_truth"]].astype(str).astype("category")
    sdata.tables[new] = table
  sdata.write(dest)
  print(f"Written to {dest}, with tables {rename['tables']} renamed and obs['{rename['ground_truth']}'] copied to obs['spatial_domain']")
