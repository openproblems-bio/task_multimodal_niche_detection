"""Download the datasets from LaminDB to resources_test/common/<dataset_id>/, where process_dataset picks them up.

A dataset that is already there is replaced, so running the script again also updates a dataset
to the version pinned in DATASETS.

Run from the root of the repository, so that lamindb connects to the instance in
`.lamin/current_instance`, with a python that has lamindb:

    conda activate lamin
    python scripts/fetch_dataset.py
"""

import shutil
from pathlib import Path

import lamindb as ln

ln.connect("openproblems-bio/openproblems-staging")

# dataset id -> (artifact uid, file name). The full uid pins one version; its first 16 characters
# alone would get whichever version is the latest
DATASETS = {
  "kidney_multimodal": ("Bt2CAJ8H4ZpqR6tE0003", "kidney.crop.spatialdata.zarr"),
  "greenwald2024_zh1007nec": ("V2jdJjT5qjg7nYSF0001", "greenwald2024_zh1007nec.spatialdata.zarr"),
  "greenwald2024_zh8811bbulk": ("1lyGqrGnCyfpPgey0000", "greenwald2024_zh8811bbulk.spatialdata.zarr"),
}

for dataset_id, (uid, filename) in DATASETS.items():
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
  shutil.copytree(path, dest)
  print(f"Copied to {dest}")
