"""Find spatial niches with scNiche on one modality of a dataset: its RNA or its protein table.

The single-modality baseline for scniche.py and scniche_combined.py. The table of --modality is
normalised, scaled and reduced to a PCA, as that modality's block in scniche.py. That matrix is
scNiche's expression view `X_data`. scNiche (https://github.com/ZJUFanLab/scNiche) adds the mean
`X_data` of each cell's spatial nearest neighbours as a second view (`X_data_nbr`), learns one
embedding that fuses the views, and niches are k-means clusters of that embedding, as in scNiche's
tutorials. scNiche's third view, the cell-type composition of the neighbours (`X_cn_norm`), is left
out by default, because not every dataset has cell types: pass --celltype_key to add it.

Needs the scniche312 conda env (envs/environment.scniche312.yaml). That env pins numpy 1.x, so it
cannot read the zarr v3 SpatialData: its tables are first exported to h5ad by
data_processors/export_tables.py. run_benchmark.py runs both steps; by hand:

    conda run -n SEDR313 python python/data_processors/export_tables.py
    /opt/miniconda3/envs/scniche312/bin/python python/methods/scniche_single_modality.py --modality rna
    /opt/miniconda3/envs/scniche312/bin/python python/methods/scniche_single_modality.py --modality protein

(Call the env's python directly: `conda run -n scniche312 python` picks up the python of another
env if that env's bin comes first on PATH.)
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("DGLBACKEND", "pytorch")  # must be set before scniche imports dgl
# python/methods/ holds scniche.py: take this folder off the import path, so that `import scniche`
# finds the package and not that script
sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import scniche as sn
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

METHOD_ID = "scniche"  # the output's method_id is scniche_<modality>, e.g. scniche_rna
# modality -> name of its table in the SpatialData, i.e. of its file in --input
TABLES = {"rna": "table", "protein": "protein"}
# modality -> default number of PCs, as in scniche.py
N_PCS = {"rna": 50, "protein": 20}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument(
  "--input",
  default="output/python/tables",
  help="Folder with one h5ad file per table of the SpatialData, from data_processors/export_tables.py.",
)
parser.add_argument("--modality", required=True, choices=list(TABLES), help="The table to find niches in.")
parser.add_argument("--output", help="Default: output/python/scniche_<modality>/prediction.anndata.zarr.")
parser.add_argument(
  "--n_top_genes",
  type=int,
  default=2000,
  help="RNA: keep only the most variable genes (scanpy's seurat_v3 flavor, as in SEDR's tutorials); "
  "0 keeps all genes.",
)
parser.add_argument("--n_pcs", type=int, help=f"PCs of the modality. Default: {N_PCS}, as in scniche.py.")
parser.add_argument(
  "--n_neighbors",
  type=int,
  default=20,
  help="Spatial neighbours per cell for the neighbourhood views (scNiche's k_cutoff).",
)
parser.add_argument(
  "--celltype_key",
  default="",
  help="obs column of the RNA table with the cell types, for the cell-type composition view, "
  "e.g. cell_label. Empty (the default) leaves that view out.",
)
parser.add_argument("--n_clusters", type=int, default=10, help="Number of niches.")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--lr", type=float, default=0.01)
parser.add_argument(
  "--cells_per_batch",
  type=int,
  default=5000,
  help="scNiche trains on random batches of about this many cells; its graphs are dense per batch.",
)
parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()
method_id = f"{METHOD_ID}_{args.modality}"
output_path = args.output or f"output/python/{method_id}/prediction.anndata.zarr"
n_pcs = args.n_pcs or N_PCS[args.modality]


def top_genes(counts, n_top):
  """The columns of the n_top most variable genes in counts; all columns if there are no more than n_top."""
  if not 0 < n_top < counts.shape[1]:
    return slice(None)
  hvg = sc.pp.highly_variable_genes(ad.AnnData(counts), flavor="seurat_v3", n_top_genes=n_top, inplace=False)
  print(f"  rna: the {n_top} most variable of {counts.shape[1]} genes", flush=True)
  return hvg["highly_variable"].to_numpy()


sn.pp.set_seed()  # scNiche's fixed seed, 123

print("Reading input files", flush=True)
# the cells and their coordinates come from the RNA table, also for protein, so that every method
# predicts niches for the same cells
rna = ad.read_h5ad(Path(args.input) / f"{TABLES['rna']}.h5ad")
cells = rna.obs_names
table = rna if args.modality == "rna" else ad.read_h5ad(Path(args.input) / f"{TABLES[args.modality]}.h5ad")[cells]

print(f"Building the expression view from {args.modality}", flush=True)
X = table.X  # the counts: see data_processors/export_tables.py
if args.modality == "rna":
  X = X[:, top_genes(X, args.n_top_genes)]
X = X.toarray() if sp.issparse(X) else np.asarray(X)
X = X.astype(np.float32)
if args.modality == "rna":
  X = np.log1p(X / np.maximum(X.sum(1, keepdims=True), 1) * 1e4)
else:
  X = np.log1p(np.clip(X, 0, None))
X = StandardScaler().fit_transform(X).clip(-10, 10)
n_comp = int(min(n_pcs, X.shape[1], X.shape[0] - 1))
X_input = PCA(n_components=n_comp, random_state=0).fit_transform(X).astype(np.float32)
print(f"  {args.modality}: {X.shape[1]} features -> {n_comp} PCs", flush=True)
X_input *= np.sqrt(X_input.shape[1] / X_input.var(0).sum())  # mean per-dimension variance 1

print("Building the neighbourhood views", flush=True)
obs = rna.obs[[args.celltype_key]].copy() if args.celltype_key else pd.DataFrame(index=cells)
adata = ad.AnnData(obs=obs, obsm={"spatial": np.asarray(rna.obsm["spatial"]), "X_input": X_input})
# X_data = X_input, X_data_nbr = mean X_input of the spatial neighbours (`layer_key` is an obsm key)
adata = sn.pp.cal_spatial_exp(adata, layer_key="X_input", mode="KNN", k_cutoff=args.n_neighbors, verbose=False)
views = ["X_data", "X_data_nbr"]
if args.celltype_key:
  # X_cn_norm = cell-type fractions among the cell and its spatial neighbours
  adata = sn.pp.cal_spatial_neighbors(
    adata, celltype_key=args.celltype_key, mode="KNN", k_cutoff=args.n_neighbors, verbose=False
  )
  views = ["X_cn_norm", *views]
print(f"  views: {', '.join(views)}", flush=True)

print(f"Training scNiche on {args.device}", flush=True)
batch_num = max(1, int(np.ceil(adata.n_obs / args.cells_per_batch)))
adata = sn.pp.prepare_data_batch(adata, choose_views=views, batch_num=batch_num, verbose=False)
model = sn.tr.Runner_batch(adata, choose_views=views, device=args.device, verbose=False)
adata = model.fit(lr=args.lr, epochs=args.epochs)

print("Clustering the scNiche embedding with k-means", flush=True)
adata = sn.tr.clustering(adata, target_k=args.n_clusters, add_key="niche")
label_pred = adata.obs["niche"].cat.codes.to_numpy() + 1  # Niche0, Niche1, ... -> 1, 2, ...
print(f"  niche sizes: {np.bincount(label_pred)[1:].tolist()}", flush=True)

print("Writing output file", flush=True)
output = ad.AnnData(
  # object-dtype index: this env's anndata does not write pandas string arrays by default
  obs=pd.DataFrame({"label_pred": label_pred.astype(str)}, index=cells.astype(object)),
  obsm={"X_scniche": adata.obsm["X_scniche"]},
  uns={
    "dataset_id": rna.uns.get("dataset_id", "unknown"),
    "normalization_id": "log_cp10k" if args.modality == "rna" else "log1p",
    "method_id": method_id,
    "modality": args.modality,
  },
)
Path(output_path).parent.mkdir(parents=True, exist_ok=True)
output.write_zarr(output_path)
