"""Download the dataset from LaminDB to resources_test/, where process_dataset picks it up.

Run from the root of the repository, so that lamindb connects to the instance in
`.lamin/current_instance`:

    uv run scripts/fetch_dataset.py
"""

import shutil

import lamindb as ln

ln.connect("openproblems-bio/openproblems-staging")

# the multimodal kidney dataset for the template
UID = "Bt2CAJ8H4ZpqR6tE0001"
DEST = "resources_test/common/kidney_multimodal/kidney.crop.spatialdata.zarr"

artifact = ln.Artifact.get(UID)
print(artifact.description)

# download to the lamindb cache, then copy to where process_dataset expects it.
# is_run_input=False: only read, don't record this download in the instance
path = artifact.cache(is_run_input=False)
shutil.copytree(path, DEST, dirs_exist_ok=True)
print(f"Copied to {DEST}")
