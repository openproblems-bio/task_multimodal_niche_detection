"""Homogeneity: does each predicted niche type stay inside one annotated domain?

Our ground truth (`spatial_domain`) is coarser than niches: a domain such as "tumour" can hold several niche types.
So splitting a domain into several niche types is fine, and mixing two domains in one niche type is the error.
Homogeneity scores exactly that (Rosenberg & Hirschberg 2007, V-measure):

    homogeneity = 1 - H(domain | niche) / H(domain)

H(domain) is how uncertain a cell's domain is when nothing is known; H(domain | niche) is what is left once the cell's
niche type is known. 1 = every niche type lies inside one domain; 0 = the niche types say nothing about the domains.
Computed with sklearn.metrics.homogeneity_score, on the cells inside an annotated domain only.

Homogeneity rises with the number of niche types (one type per cell scores 1), so more niche types than the shared
number would inflate it. The script fails if the prediction has more than --n_niches niche types (default 10). Fewer
are allowed: an empty niche type adds nothing to H(domain | niche), so 4 niche types score exactly as 10 types of
which 6 are empty, and returning fewer can only lower a method's score, never raise it. This is what lets the true
domains (3 to 5 of them) be scored directly, at exactly 1. The script also fails if the dataset has no ground truth.

Needs anndata, spatialdata and scikit-learn (e.g. envs/environment.metrics.yaml):

    python python/metrics/homogeneity.py --prediction output/python/sedr/prediction.anndata.zarr
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import homogeneity_score

METRIC_ID = "homogeneity"
GROUND_TRUTH = "spatial_domain"
# cells outside every annotated domain (kidney: 'unannotated', glioblastoma: 'unspecified'; missing values too)
UNLABELLED = {"unannotated", "unspecified"}


def labelled_domains(domains):
  """The ground truth with unannotated cells set to missing. Fails if fewer than two domains are left."""
  domains = pd.Series(domains, dtype=object)
  domains = domains.where(~domains.isin(UNLABELLED) & domains.notna())
  n_domains = domains.dropna().nunique()
  if n_domains < 2:
    raise ValueError(f"the ground truth has {n_domains} annotated domain(s); homogeneity needs at least 2")
  return domains


def homogeneity(domains, labels):
  """Homogeneity of the niche labels with respect to the domains, over the cells with a domain."""
  domains = labelled_domains(domains)
  keep = domains.notna().to_numpy()
  return float(homogeneity_score(domains[keep].astype(str), np.asarray(labels)[keep].astype(str)))


def check_n_niches(labels, n_niches):
  """At most n_niches niche types: more would inflate homogeneity; fewer can only lower it (see the module docstring)."""
  n = pd.Series(labels).nunique()
  if n > n_niches:
    raise ValueError(f"the prediction has {n} niche types, at most {n_niches} are allowed: more niche types inflate "
                     "homogeneity, so methods are only comparable up to the same number")


def main():
  import spatialdata as sd

  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--input", default="resources_test/common/kidney_multimodal/kidney.crop.spatialdata.zarr")
  parser.add_argument("--prediction", required=True, help="AnnData zarr of a method, with obs 'label_pred'.")
  parser.add_argument("--output", default=None, help="Default: score_<metric>.h5ad next to the prediction.")
  parser.add_argument("--table", default="table", help="Table whose obs holds the ground truth and defines the cells.")
  parser.add_argument("--n_niches", type=int, default=10, help="The most niche types a method may return.")
  args = parser.parse_args()
  output = Path(args.output or Path(args.prediction).parent / f"score_{METRIC_ID}.h5ad")

  print("Reading input files", flush=True)
  table = sd.read_zarr(args.input, selection=("tables",)).tables[args.table]
  prediction = ad.read_zarr(args.prediction)

  if GROUND_TRUTH not in table.obs:
    raise ValueError(f"the dataset has no ground truth: table '{args.table}' has no obs column '{GROUND_TRUTH}'")
  if len(prediction) != len(table) or not prediction.obs_names.isin(table.obs_names).all():
    raise ValueError(f"the prediction must have one row per cell of table '{args.table}'")
  labels = prediction.obs["label_pred"].reindex(table.obs_names)
  if labels.isna().any():
    raise ValueError(f"{labels.isna().sum()} cells have no predicted niche")
  check_n_niches(labels, args.n_niches)

  domains = table.obs[GROUND_TRUTH].astype(object)
  value = homogeneity(domains, labels.to_numpy())
  n_scored = int(labelled_domains(domains).notna().sum())
  print(f"  {METRIC_ID}: {value:.3f} ({n_scored} of {len(table)} cells in an annotated domain)", flush=True)

  print("Writing output file", flush=True)
  output.parent.mkdir(parents=True, exist_ok=True)
  ad.AnnData(uns={
    "dataset_id": prediction.uns["dataset_id"],
    "normalization_id": prediction.uns["normalization_id"],
    "method_id": prediction.uns["method_id"],
    "metric_ids": [METRIC_ID],
    "metric_values": [value],
  }).write_h5ad(output)


if __name__ == "__main__":
  main()
