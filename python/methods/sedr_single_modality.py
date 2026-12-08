"""Find spatial niches with SEDR on one modality of a SpatialData: its RNA or its protein table.

The single-modality baseline for sedr.py and sedr_combined.py. The table of --modality is
normalised, scaled and reduced to a PCA, as that modality's block in sedr.py, and SEDR
(https://github.com/JinmiaoChenLab/SEDR) is trained on it over a spatial kNN graph. Niches are then
found by clustering the SEDR latent space.

Needs the SEDR313 conda env (envs/environment.SEDR313.yaml):

    conda run -n SEDR313 python python/methods/sedr_single_modality.py --modality rna
    conda run -n SEDR313 python python/methods/sedr_single_modality.py --modality protein
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import spatialdata as sd
import torch
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import SEDR
from SEDR.SEDR_module import SEDR_module

METHOD_ID = "sedr"  # the output's method_id is sedr_<modality>, e.g. sedr_rna
# modality -> name of its table in the SpatialData
TABLES = {"rna": "table", "protein": "protein"}
# modality -> default number of PCs, as in sedr.py
N_PCS = {"rna": 50, "protein": 20}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--input", default="resources_test/common/kidney_multimodal/kidney.crop.spatialdata.zarr")
parser.add_argument("--modality", required=True, choices=list(TABLES), help="The table to find niches in.")
parser.add_argument("--output", help="Default: output/python/sedr_<modality>/prediction.anndata.zarr.")
parser.add_argument(
  "--n_top_genes",
  type=int,
  default=2000,
  help="RNA: keep only the most variable genes (scanpy's seurat_v3 flavor, as in SEDR's tutorials); "
  "0 keeps all genes.",
)
parser.add_argument("--n_pcs", type=int, help=f"PCs of the modality. Default: {N_PCS}, as in sedr.py.")
parser.add_argument("--n_neighbors", type=int, default=12, help="Neighbours per cell in the spatial kNN graph.")
parser.add_argument("--n_clusters", type=int, default=10, help="Number of niches.")
parser.add_argument(
  "--clustering",
  choices=["gmm", "mclust"],
  default="gmm",
  help="gmm: scikit-learn Gaussian mixture with tied covariance, the equivalent of mclust 'EEE'. "
  "mclust: SEDR.mclust_R, which needs R and mclust (both are in the SEDR313 env).",
)
parser.add_argument("--seed", type=int, default=2023)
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


def to_torch_sparse(m):
  m = m.tocoo().astype(np.float32)
  idx = torch.from_numpy(np.vstack((m.row, m.col)).astype(np.int64))
  return torch.sparse_coo_tensor(idx, torch.from_numpy(m.data), m.shape).coalesce()


def sparse_graph_dict(xy, k, seed, n_neg=1):
  """The graph of SEDR.graph_construction(mode='KNN') and SEDR.Sedr.mask_generator, built sparse.

  SEDR's own versions use a dense N x N distance matrix and an O(N^2) Python loop, which do not
  scale past a few tens of thousands of cells.
  """
  n = len(xy)
  _, nn = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy)
  rows = np.repeat(np.arange(n), k)
  A = sp.coo_matrix((np.ones(n * k, np.float32), (rows, nn[:, 1:].ravel())), shape=(n, n)).tocsr()
  A = ((A + A.T) > 0).astype(np.float32)
  A.setdiag(0)
  A.eliminate_zeros()
  # normalised adjacency D^-1/2 (A+I) D^-1/2, as in SEDR.preprocess_graph
  A_ = A + sp.eye(n, dtype=np.float32)
  dinv = sp.diags(np.power(np.asarray(A_.sum(1)).ravel(), -0.5))
  adj_label = to_torch_sparse(A_)
  # reconstruction mask: every edge as a positive (1) plus one random partner per edge as a negative (0)
  g = torch.Generator().manual_seed(seed)
  pos = adj_label.indices()
  neg_rows = pos[0].repeat_interleave(n_neg)
  neg_cols = torch.randint(0, n, (len(neg_rows),), generator=g)
  idx = torch.cat([pos, torch.stack([neg_rows, neg_cols])], 1)
  val = torch.cat([adj_label.values(), torch.zeros(len(neg_rows))])
  print(f"  {n} cells, k={k}, mean degree {A.nnz / n:.1f}", flush=True)
  return {
    "adj_norm": to_torch_sparse(dinv @ A_ @ dinv),
    "adj_label": adj_label,
    "norm_value": n * n / float((n * n - A_.sum()) * 2),
    "mask": torch.sparse_coo_tensor(idx, val, (n, n)).coalesce(),
  }


SEDR.fix_seed(args.seed)

print("Reading input file", flush=True)
sdata = sd.read_zarr(args.input, selection=("tables",))
# the cells and their coordinates come from the RNA table, also for protein, so that every method
# predicts niches for the same cells
rna = sdata.tables[TABLES["rna"]]
cells = rna.obs_names
xy = np.asarray(rna.obsm["spatial"])

print(f"Building the SEDR input from {args.modality}", flush=True)
table = sdata.tables[TABLES[args.modality]][cells]
# the counts are in layers['counts'] (as in the kidney crop) or else in X
X = table.layers["counts"] if "counts" in table.layers else table.X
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
X_input = PCA(n_components=n_comp, random_state=args.seed).fit_transform(X).astype(np.float32)
print(f"  {args.modality}: {X.shape[1]} features -> {n_comp} PCs", flush=True)
X_input *= np.sqrt(X_input.shape[1] / X_input.var(0).sum())  # mean per-dimension variance 1

print("Building the spatial graph", flush=True)
graph_dict = sparse_graph_dict(xy, args.n_neighbors, args.seed)

print(f"Training SEDR on {args.device}", flush=True)
net = SEDR.Sedr(X_input, graph_dict, mode="clustering", device=args.device)
# SEDR builds its DEC head with 10 clusters; rebuild it to match --n_clusters
net.model = SEDR_module(net.input_dim, dec_clsuter_n=args.n_clusters).to(args.device)
net.train_with_dec()
latent, _, _, _ = net.process()

print(f"Clustering the SEDR latent space with {args.clustering}", flush=True)
if args.clustering == "mclust":
  adata = ad.AnnData(obs=pd.DataFrame(index=cells), obsm={"SEDR": latent.astype(np.float64)})
  SEDR.mclust_R(adata, args.n_clusters, use_rep="SEDR", key_added="niche", random_seed=args.seed)
  label_pred = adata.obs["niche"].astype(int).to_numpy()
else:
  # fit on the latent PCs with non-negligible variance: collinear latent dimensions make the
  # tied covariance singular otherwise
  pca = PCA(random_state=args.seed).fit(latent)
  L = pca.transform(latent)[:, pca.explained_variance_ratio_ > 1e-4]
  gmm = GaussianMixture(
    n_components=args.n_clusters,
    covariance_type="tied",
    max_iter=300,
    reg_covar=1e-4 * float(np.median(L.var(0))),
    random_state=args.seed,
  )
  label_pred = gmm.fit_predict(L) + 1
print(f"  niche sizes: {np.bincount(label_pred)[1:].tolist()}", flush=True)

print("Writing output file", flush=True)
output = ad.AnnData(
  obs={"label_pred": label_pred.astype(str)},
  obsm={"X_sedr": latent},
  uns={
    "dataset_id": rna.uns.get("dataset_id", Path(args.input).parent.name),
    "normalization_id": "log_cp10k" if args.modality == "rna" else "log1p",
    "method_id": method_id,
    "modality": args.modality,
  },
)
output.obs_names = cells
Path(output_path).parent.mkdir(parents=True, exist_ok=True)
output.write_zarr(output_path)
