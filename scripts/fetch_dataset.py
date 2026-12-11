"""Download the datasets from LaminDB to resources_test/common/<dataset_id>/, where process_dataset picks them up.

A dataset that is already there is replaced, so running the script again also updates a dataset
to the version given in DATASETS: the version a full uid pins, or, for a 16-character uid, the
latest version (the glioblastoma samples, which are still updated). The version fetched is printed.

A dataset that does not follow the conventions of the others is prepared on the way (see PREPARE),
so that every dataset has its RNA in the table 'table' and its protein in the table 'protein', on the
same cells at the same coordinates (obsm['spatial']), and its ground truth, if it has one, in
table.obs['spatial_domain'], which is what the methods and scripts/visualise_results/plot_niches.qmd
read.

Most datasets are in the instance openproblems-bio/openproblems-staging; those that may not be shared
are in openproblems-bio/private (see INSTANCES), which needs access to that instance.

Run from the root of the repository, with a python that has lamindb and spatialdata:

    conda activate lamin
    python scripts/fetch_dataset.py

or, for some of the datasets only, name them:

    python scripts/fetch_dataset.py spatialglue_sim
"""

import shutil
import sys
from pathlib import Path

import lamindb as ln
import numpy as np
import spatialdata as sd

ln.connect("openproblems-bio/openproblems-staging")
PRIVATE = "openproblems-bio/private"

# dataset id -> (artifact uid, file name). The full uid pins one version; its first 16 characters
# alone would get whichever version is the latest
DATASETS = {
  "kidney_multimodal": ("Bt2CAJ8H4ZpqR6tE0003", "kidney.crop.spatialdata.zarr"),
  # glioblastoma, Visium RNA + CODEX protein on adjacent sections (Greenwald et al. 2024): the latest
  # version of each sample. zh1007inf has no hypoxia scores (not spatially structured in both modalities)
  "greenwald2024_zh1007nec": ("V2jdJjT5qjg7nYSF", "greenwald2024_zh1007nec.spatialdata.zarr"),
  "greenwald2024_zh1007inf": ("T6l6N9XFcxj3qRa4", "greenwald2024_zh1007inf.spatialdata.zarr"),
  "greenwald2024_zh8811bbulk": ("1lyGqrGnCyfpPgey", "greenwald2024_zh8811bbulk.spatialdata.zarr"),
  "greenwald2024_zh916t1": ("PnMW7NAyjEUSVrtR", "greenwald2024_zh916t1.spatialdata.zarr"),
  "greenwald2024_zh881t1": ("0kD8cl0ZYc4Yjiac", "greenwald2024_zh881t1.spatialdata.zarr"),
  # simulated RNA + protein (ADT) spots with 5 domains, from SpatialGlue (Long et al. 2024)
  "spatialglue_sim": ("POOok19WJE97R4Kn0000", "spatialglue_sim.spatialdata.zarr"),
  # the whole section of which kidney_multimodal is a crop: 465,228 cells
  "kidney_multimodal_full": ("kwJpBI3C7mkxFMhu0001", "kidney.spatialdata.zarr"),
  # Visium CytAssist RNA + antibody counts on the same spots, with expert annotation (SpaMosaic)
  "spamosaic_lymph_node_s1": ("lgLnmBZwQyOY0pRs0002", "spamosaic_human_lymph_node_s1.spatialdata.zarr"),
  "spamosaic_lymph_node_s2": ("0PdA74YFlJRIgVuF0002", "spamosaic_human_lymph_node_s2.spatialdata.zarr"),
  "spamosaic_lymph_node_s3": ("AiObeuwKHmRNC7Zv0002", "spamosaic_human_lymph_node_s3.spatialdata.zarr"),
  # private: Xenium RNA + protein of a lung (MPII), and SpaceHack 2026 crops of a colorectal cancer liver
  # metastasis (one of the three crops) and of a glioblastoma
  "lung_multimodal": ("SzKzTvA7eYjuUuQY0001", "lung_multimodal.spatialdata.zarr"),
  "xenium_crc_crop_01": ("bmoi2v3GgEMqZ31k0000", "xenium_multimodal_crc_crop_01.spatialdata.zarr"),
  "xenium_gbm_crop_01": ("2vmw9WAx41QXP7Jm0000", "xenium_multimodal_gbm_crop_01.spatialdata.zarr"),
}
# dataset id -> its LaminDB instance, where it is not openproblems-bio/openproblems-staging
INSTANCES = {
  "lung_multimodal": PRIVATE,
  "xenium_crc_crop_01": PRIVATE,
  "xenium_gbm_crop_01": PRIVATE,
}


def rename_tables(sdata, names):
  """Rename tables of sdata, as {old name: new name}."""
  tables = {old: sdata.tables[old] for old in names}
  for old in names:
    del sdata.tables[old]
  for old, new in names.items():
    sdata.tables[new] = tables[old]


def prepare_spatialglue_sim(sdata):
  """Tables RNA, ADT -> table, protein; the ground truth obs['groundtruth'] (0-4) copied to obs['spatial_domain']."""
  rename_tables(sdata, {"RNA": "table", "ADT": "protein"})
  for table in sdata.tables.values():
    table.obs["spatial_domain"] = table.obs["groundtruth"].astype(str).astype("category")


MIN_COUNTS = 10


def prepare_lung_multimodal(sdata):
  """The cells with fewer than MIN_COUNTS transcripts left out of both tables.

  Version 0001 in LaminDB is already prepared as the other datasets are: RNA in table 'table'; in table 'protein' only
  the 52 antibody markers of the immunofluorescence (without the DAPI and H&E channels of version 0000); no cells
  without protein values; both tables on the same cells, at the same coordinates. Left to do: this section has few
  transcripts per cell (median 49), and 3% of its cells have fewer than 10. Several of those have the same RNA profile,
  and muon's WNN, which SpatialLeiden uses to combine the modalities, then divides 0 by 0 and gives NaN weights, with
  which Leiden breaks every cell into a niche of its own.
  """
  rna, protein = sdata.tables["table"], sdata.tables["protein"]
  if not (rna.obs_names == protein.obs_names).all():
    sys.exit("lung_multimodal: the RNA and protein tables are not on the same cells in the same order")
  counts = np.asarray(rna.X.sum(axis=1)).ravel()
  keep = counts >= MIN_COUNTS
  sdata.tables["table"], sdata.tables["protein"] = rna[keep].copy(), protein[keep].copy()
  print(f"  {(~keep).sum()} cells with fewer than {MIN_COUNTS} transcripts left out, {keep.sum()} cells left")


# dataset id -> how it is prepared (the others are copied as they are)
PREPARE = {
  "spatialglue_sim": prepare_spatialglue_sim,
  "lung_multimodal": prepare_lung_multimodal,
}

datasets = sys.argv[1:] or list(DATASETS)
unknown = set(datasets) - set(DATASETS)
if unknown:
  sys.exit(f"Unknown datasets: {unknown}. Choose from {list(DATASETS)}.")

for dataset_id in datasets:
  uid, filename = DATASETS[dataset_id]
  artifact = (ln.Artifact.connect(INSTANCES[dataset_id]) if dataset_id in INSTANCES else ln.Artifact).get(uid)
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
  if dataset_id not in PREPARE:
    shutil.copytree(path, dest)
    print(f"Copied to {dest}")
    continue

  sdata = sd.read_zarr(path)
  PREPARE[dataset_id](sdata)
  sdata.write(dest)
  print(f"Prepared ({PREPARE[dataset_id].__name__}) and written to {dest}")