"""Find spatial niches with SpatialGlue joint representation of the RNA and protein features.

SpatialGlue (https://github.com/JinmiaoChenLab/SpatialGlue) is run as in its Tutorial 1 (RNA + protein, 10x
Visium; https://spatialglue-tutorials.readthedocs.io): the RNA and protein are preprocessed, the spatial and feature
neighbor graphs are built, the model is trained, and the niches are found by clustering the joint representation
with mclust. Reading the input and writing the output follow sedr.py.

Needs the spatialglue conda env (envs/environment.spatialglue.yaml):

    conda run -n spatialglue python python/methods/spatialglue.py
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
import SpatialGlue

from SpatialGlue.preprocess import clr_normalize_each_cell, construct_neighbor_graph, fix_seed, pca
from SpatialGlue.SpatialGlue_pyG import Train_SpatialGlue
from SpatialGlue.utils import clustering

METHOD_ID = "spatialglue"
# modality -> name of its table in the SpatialData
TABLES = {"rna": "table", "protein": "protein"}

## SpatialGlus originally uses mclust in R, but tends to fail

def mclust_R(adata, num_cluster, modelNames="EEE", used_obsm="emb_pca", random_seed=2020):
  """SpatialGlue.utils.mclust_R for rpy2 3.6 and mclust 6.1; the R calls are the same.

  Two changes. rpy2 3.6 removed numpy2ri.activate(): calling it raises an error, and the matrix is converted
  by numpy2rpy alone. And Mclust does deparse(call$data), which for a matrix that rpy2 puts into the call
  itself gives hundreds of strings and then fails in dimnames<-: Mclust is called through an R function whose
  argument is named, so that deparse gives one name.
  """
  np.random.seed(random_seed)
  import rpy2.robjects as robjects
  from rpy2.robjects import numpy2ri

  robjects.r.library("mclust")
  r_random_seed = robjects.r["set.seed"]
  r_random_seed(random_seed)
  rmclust = robjects.r("function(data, G, modelNames) Mclust(data, G, modelNames)")

  res = rmclust(numpy2ri.numpy2rpy(adata.obsm[used_obsm]), num_cluster, modelNames)
  mclust_res = np.array(res[-2])

  adata.obs["mclust"] = mclust_res
  adata.obs["mclust"] = adata.obs["mclust"].astype("int")
  adata.obs["mclust"] = adata.obs["mclust"].astype("category")
  return adata


SpatialGlue.utils.mclust_R = mclust_R


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--input", default="resources_test/common/kidney_multimodal/kidney.crop.spatialdata.zarr")
parser.add_argument("--output", default=f"output/python/{METHOD_ID}/prediction.anndata.zarr")
parser.add_argument("--n_clusters", type=int, default=10, help="Number of niches.")
parser.add_argument("--seed", type=int, default=2022)
parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()

# Environment configuration
device = torch.device(args.device)

print("Reading input file", flush=True)
sdata = sd.read_zarr(args.input, selection=("tables",))
rna = sdata.tables[TABLES["rna"]]
cells = rna.obs_names
xy = np.asarray(rna.obsm["spatial"])


def counts_adata(modality):
  """The counts of one modality, with the spatial coordinates, as the AnnData tutorial reads."""
  table = sdata.tables[TABLES[modality]][cells]
  # the counts are in layers['counts'] (as in the kidney crop) or else in X
  X = table.layers["counts"] if "counts" in table.layers else table.X
  # clr_normalize_each_cell calls X.A on a sparse matrix, which current scipy no longer has: the protein is passed dense
  if modality == "protein" and sp.issparse(X):
    X = X.toarray()
  return ad.AnnData(
    X=X.astype(np.float32),
    obs=pd.DataFrame(index=cells),
    var=pd.DataFrame(index=table.var_names),
    obsm={"spatial": xy},
  )



adata_omics1 = counts_adata("rna")
adata_omics2 = counts_adata("protein")

adata_omics1.var_names_make_unique()
adata_omics2.var_names_make_unique()

# Specify data type
data_type = "10x"

# Fix random seed
fix_seed(args.seed)

print("Preprocess data", flush=True)
# RNA
sc.pp.filter_genes(adata_omics1, min_cells=10)
sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata_omics1, target_sum=1e4)
sc.pp.log1p(adata_omics1)
sc.pp.scale(adata_omics1)

adata_omics1_high = adata_omics1[:, adata_omics1.var["highly_variable"]]
adata_omics1.obsm["feat"] = pca(adata_omics1_high, n_comps=adata_omics2.n_vars - 1)

# Protein
adata_omics2 = clr_normalize_each_cell(adata_omics2)
sc.pp.scale(adata_omics2)
adata_omics2.obsm["feat"] = pca(adata_omics2, n_comps=adata_omics2.n_vars - 1)

print("Constructing neighbor graph", flush=True)
data = construct_neighbor_graph(adata_omics1, adata_omics2, datatype=data_type)

print(f"Training SpatialGlue on {args.device}", flush=True)
# define model
model = Train_SpatialGlue(data, datatype=data_type, device=device)

# train model
output = model.train()

adata = adata_omics1.copy()
adata.obsm["emb_latent_omics1"] = output["emb_latent_omics1"].copy()
adata.obsm["emb_latent_omics2"] = output["emb_latent_omics2"].copy()
adata.obsm["SpatialGlue"] = output["SpatialGlue"].copy()
adata.obsm["alpha"] = output["alpha"]
adata.obsm["alpha_omics1"] = output["alpha_omics1"]
adata.obsm["alpha_omics2"] = output["alpha_omics2"]

print("Clustering the joint representation with mclust", flush=True)
tool = "mclust"  # mclust, leiden, and louvain
clustering(adata, key="SpatialGlue", add_key="SpatialGlue", n_clusters=args.n_clusters, method=tool, use_pca=True)
label_pred = adata.obs["SpatialGlue"].astype(int).to_numpy()
print(f"  niche sizes: {np.bincount(label_pred)[1:].tolist()}", flush=True)

print("Writing output file", flush=True)
result = ad.AnnData(
  obs={"label_pred": label_pred.astype(str)},
  obsm={"X_spatialglue": adata.obsm["SpatialGlue"]},
  uns={
    "dataset_id": rna.uns.get("dataset_id", Path(args.input).parent.name),
    "normalization_id": "log_cp10k",
    "method_id": METHOD_ID,
  },
)
result.obs_names = cells
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
result.write_zarr(args.output)