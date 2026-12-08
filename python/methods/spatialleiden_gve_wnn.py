"""Find spatial niches with SpatialLeiden (multiplex Leiden, GVE backend) on the RNA and protein tables of a SpatialData.

Each modality is normalised (RNA: log-CP10k; protein: CLR per cell, or log1p), scaled and reduced to its own PCA.
A kNN graph per modality is combined by weighted nearest neighbours (WNN, muon), a spatial neighbour graph is built
with squidpy, and both graphs are clustered jointly with multiplex Leiden (SpatialLeiden, GVE backend, deterministic
with one thread). By default one shared resolution is searched (bisection) that gives --n_clusters niches; with
--n_clusters 0 the two resolutions --resolution_wnn / --resolution_spatial are used instead.

RNA and protein are matched by the cell id of the tables (the instance_key of their spatialdata_attrs), not by
row order; every RNA cell must be in the protein table. The output has one niche per RNA cell.

Needs the spatialleiden_gve_wnn conda env (envs/environment.spatialleiden_gve_wnn.yaml):

    conda run -n spatialleiden_gve_wnn python python/methods/spatialleiden_gve_wnn.py
"""

import argparse
from pathlib import Path

import anndata as ad
import gveleiden  # noqa: F401  backend="gve" of spatialleiden; imported here so a missing install fails early
import muon as mu
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import spatialdata as sd
import squidpy as sq
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from spatialleiden import distance2connectivity, multiplex_leiden

METHOD_ID = "spatialleiden_gve_wnn"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--input", default="resources_test/common/kidney_multimodal/kidney.crop.spatialdata.zarr")
parser.add_argument("--output", default=f"output/python/{METHOD_ID}/prediction.anndata.zarr")
parser.add_argument("--modalities", default="rna,protein", help="Comma-separated subset of: rna, protein.")
parser.add_argument("--table_rna", default="table", help="Name of the RNA table in the SpatialData.")
parser.add_argument("--table_protein", default="protein", help="Name of the protein table in the SpatialData.")
parser.add_argument("--protein_norm", choices=["clr", "log1p"], default="clr",
                    help="clr: log1p minus its mean per cell; log1p: as in sedr.py.")
parser.add_argument("--n_pcs_rna", type=int, default=50, help="PCs of RNA.")
parser.add_argument("--n_pcs_protein", type=int, default=20, help="PCs of protein (at most n_proteins - 1).")
parser.add_argument("--n_neighbors", type=int, default=15, help="kNN per modality, on its PCs.")
parser.add_argument("--wnn_bandwidth", type=int, default=20, help="n_bandwidth_neighbors of muon WNN.")
parser.add_argument("--wnn_multineighbors", type=int, default=200, help="n_multineighbors of muon WNN.")
parser.add_argument("--spatial_graph", default="knn", choices=["knn", "delaunay", "radius", "grid"],
                    help="knn / delaunay / radius: segmented cells (e.g. Xenium); grid: Visium (6) or square bins (4, 8).")
parser.add_argument("--spatial_n_neighbors", type=int, default=12, help="For knn and grid.")
parser.add_argument("--spatial_radius", type=float, default=None, help="For radius.")
parser.add_argument("--spatial_weight", type=float, default=0.5,
                    help="Weight of the spatial layer relative to the expression layer (= 1); 0 = no spatial layer.")
parser.add_argument("--n_clusters", type=int, default=10, help="Number of niches; 0 = use the two resolutions.")
parser.add_argument("--resolution_wnn", type=float, default=0.5, help="Only with --n_clusters 0.")
parser.add_argument("--resolution_spatial", type=float, default=0.5, help="Only with --n_clusters 0.")
parser.add_argument("--n_threads", type=int, default=1, help="GVE threads; 1 is deterministic.")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()


def cell_ids(table):
  """Cell id of every row: the instance_key column (with the region if ids repeat), else obs_names."""
  attrs = table.uns.get("spatialdata_attrs", {})
  key, region_key = attrs.get("instance_key"), attrs.get("region_key")
  if key not in table.obs:
    return pd.Index(table.obs_names)
  ids = table.obs[key].astype(str)
  if ids.duplicated().any() and region_key in table.obs:
    ids = table.obs[region_key].astype(str) + ":" + ids
  return pd.Index(ids)


def match(table, rna):
  """Rows of `table` in the order of the RNA cells."""
  idx = cell_ids(table).get_indexer(cell_ids(rna))
  if (idx < 0).any():
    raise ValueError(f"{(idx < 0).sum()} of {rna.n_obs} RNA cells are not in the protein table")
  table = table[idx].copy()
  table.obs_names = rna.obs_names
  if "spatial" in table.obsm and not np.allclose(table.obsm["spatial"], rna.obsm["spatial"]):
    print("  warning: the matched cells have different coordinates in the two tables", flush=True)
  return table


def dense(X):
  return np.asarray(X.toarray() if sp.issparse(X) else X, dtype=np.float32)


def counts(table):
  """The counts, which are in layers['counts'] (as in the kidney crop) or else in X."""
  return dense(table.layers["counts"] if "counts" in table.layers else table.X)


def pcs(X, n_comp):
  X = StandardScaler().fit_transform(X).clip(-10, 10)
  n_comp = int(min(n_comp, X.shape[1] - 1, X.shape[0] - 1))
  return PCA(n_components=n_comp, random_state=args.seed).fit_transform(X)


def spatial_graph(xy):
  """squidpy.gr.spatial_neighbors as in the SpatialLeiden docs: grid -> connectivities (unweighted);
  knn / delaunay / radius (coord_type generic) -> spatialleiden.distance2connectivity of the distances (1 - d/d_max)."""
  a = ad.AnnData(obsm={"spatial": xy})
  kind = args.spatial_graph
  if kind == "grid":
    sq.gr.spatial_neighbors(a, coord_type="grid", n_neighs=args.spatial_n_neighbors)
    return sp.csr_matrix(a.obsp["spatial_connectivities"])
  kw = {"knn": {"n_neighs": args.spatial_n_neighbors}, "delaunay": {"delaunay": True},
        "radius": {"radius": args.spatial_radius}}[kind]
  sq.gr.spatial_neighbors(a, coord_type="generic", **kw)
  return sp.csr_matrix(distance2connectivity(a.obsp["spatial_distances"]))


def leiden(graphs, resolutions, weights):
  return np.asarray(multiplex_leiden(
    *graphs, directed=False, partition_kwargs=[{"resolution_parameter": r} for r in resolutions],
    layer_weights=weights, backend="gve", n_threads=args.n_threads))


print("Reading input file", flush=True)
sdata = sd.read_zarr(args.input, selection=("tables",))
modalities = args.modalities.split(",")
unknown = set(modalities) - {"rna", "protein"}
if unknown:
  raise ValueError(f"Unknown modalities: {unknown}. Choose from ['rna', 'protein'].")
rna = sdata.tables[args.table_rna]
cells = rna.obs_names
xy = np.asarray(rna.obsm["spatial"], dtype=float)

print("Preprocessing", flush=True)
mods = {}
for modality in modalities:
  if modality == "rna":
    X = counts(rna)
    X = np.log1p(X / np.maximum(X.sum(1, keepdims=True), 1) * 1e4)
    Z = pcs(X, args.n_pcs_rna)
  else:
    X = np.clip(counts(match(sdata.tables[args.table_protein], rna)), 0, None)
    X = np.log1p(X)
    if args.protein_norm == "clr":
      X = X - X.mean(1, keepdims=True)
    Z = pcs(X, args.n_pcs_protein)
  print(f"  {modality}: {X.shape[1]} features -> {Z.shape[1]} PCs", flush=True)
  m = ad.AnnData(obs=pd.DataFrame(index=cells), obsm={"X_pca": Z})
  sc.pp.neighbors(m, n_neighbors=args.n_neighbors, use_rep="X_pca", random_state=args.seed)
  mods[modality] = m

print("Building the graphs", flush=True)
if len(mods) > 1:
  mdata = mu.MuData(mods)
  mu.pp.neighbors(mdata, n_bandwidth_neighbors=args.wnn_bandwidth, n_multineighbors=args.wnn_multineighbors,
                  key_added="wnn", random_state=args.seed)
  expression = mdata.obsp["wnn_connectivities"].tocsr()
else:
  expression = next(iter(mods.values())).obsp["connectivities"].tocsr()
graphs, weights = [expression], [1.0]
if args.spatial_weight > 0:
  graphs.append(spatial_graph(xy))
  weights.append(args.spatial_weight)

print("Clustering", flush=True)
if args.n_clusters == 0:
  resolutions = [args.resolution_wnn, args.resolution_spatial][:len(graphs)]
  label_pred = leiden(graphs, resolutions, weights)
else:  # one shared resolution, bisection on a log scale
  # the niche count is a step function of the resolution, so some counts are unreachable: keep the
  # closest one seen and fall back to it once the bracket has collapsed
  lo, hi = 1e-5, 10.0
  best = None
  for _ in range(50):
    r = np.sqrt(lo * hi)
    label_pred = leiden(graphs, [r] * len(graphs), weights)
    n = np.unique(label_pred).size
    if best is None or abs(n - args.n_clusters) < best[0]:
      best = (abs(n - args.n_clusters), r, n, label_pred)
    if n == args.n_clusters:
      break
    lo, hi = (lo, r) if n > args.n_clusters else (r, hi)
    if hi / lo < 1 + 1e-9:
      break
  if n != args.n_clusters:
    _, r, n, label_pred = best
    print(f"  warning: no resolution gives {args.n_clusters} niches; using the closest, {n}", flush=True)
  resolutions = [float(r)] * len(graphs)
print(f"  {np.unique(label_pred).size} niches, resolutions {resolutions}", flush=True)
print(f"  niche sizes: {np.bincount(label_pred).tolist()}", flush=True)

print("Writing output file", flush=True)
output = ad.AnnData(
  obs={"label_pred": label_pred.astype(str)},
  uns={
    "dataset_id": rna.uns.get("dataset_id", Path(args.input).parent.name),
    "normalization_id": "log_cp10k",
    "method_id": METHOD_ID,
  },
)
output.obs_names = cells
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
output.write_zarr(args.output)
