"""Find spatial niches with Novae on the RNA and protein tables of a SpatialData.

Novae (Blampey et al., Nature Methods 2025) is a graph foundation model for spatial domains: every
cell is embedded together with its 2-hop neighbourhood (GATv2 encoder, SwAV prototypes). It has no
RNA + protein mode, so each modality gets its own Novae model and the two embeddings are fused:

- RNA: the pretrained model (novae-human-0 / novae-mouse-0, from Hugging Face) fine-tuned on this
  slide. If it knows fewer than 20 of the genes, a graph-smoothed RNA PCA is used instead.
- protein: a new Novae model trained from scratch, as in Novae's proteins tutorial (quantile
  scaling, protein embeddings of size n_proteins - 1).
- fusion (--fusion):
    concat     the unit-norm latents joined with weights sqrt(1 - w), sqrt(w), so that the joint
               cosine is (1 - w) cos_rna + w cos_protein (w = --protein_weight).
    swav_head  a small MLP on both latents trained with Novae's SwAV objective between two views
               that each may drop a whole modality, so that RNA alone and protein alone must both
               predict the joint prototype codes (novae_fusion.py).
- niches: Novae's own domain assignment in the joint space. Cells go to their closest prototype
  (k-means prototypes for concat, the learned ones for swav_head) and the prototype tree is cut
  at --n_clusters (or, with --n_clusters 0, Leiden on the prototypes at --resolution).

RNA and protein are matched by cell id; every RNA cell gets a niche. Coordinates are converted to
microns with the dataset's micrometers_per_unit attribute.

Needs the novae conda env (envs/environment.novae.yaml) and internet access the first time, to
download the pretrained weights. A GPU is used when there is one; CPU works for small crops only.

    conda run -n novae python python/methods/novae_niches.py --fusion concat
    conda run -n novae python python/methods/novae_niches.py --fusion swav_head
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import novae_fusion  # noqa: E402
import novae_helpers as nh  # noqa: E402

METHOD_IDS = {"concat": "novae_concat", "swav_head": "novae_swav"}
ENTROPY_OK = 0.75  # Novae's docs: training entropy should end below this, otherwise the model may have collapsed

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--input", default="resources_test/common/kidney_multimodal/kidney.crop.spatialdata.zarr")
parser.add_argument("--output", default=None, help="Default: output/python/<method_id>/prediction.anndata.zarr.")
parser.add_argument("--fusion", choices=list(METHOD_IDS), default="concat", help="How the two latents are fused.")
parser.add_argument("--n_clusters", type=int, default=10, help="Number of niches; 0 = Leiden on the prototypes.")
parser.add_argument("--resolution", type=float, default=1.0, help="Leiden resolution, only with --n_clusters 0.")
parser.add_argument("--table_rna", default="table", help="Name of the RNA table in the SpatialData.")
parser.add_argument("--table_protein", default="protein", help="Name of the protein table in the SpatialData.")
parser.add_argument("--micrometers_per_unit", type=float, default=None,
                    help="Default: the dataset's micrometers_per_unit attribute (else a guess from cell spacing).")
parser.add_argument("--radius", type=float, default=None,
                    help="Neighbour graph radius in microns. Default: from the median neighbour distance.")
parser.add_argument("--n_prototypes", type=int, default=512, help="Prototypes of the joint niche assignment.")
parser.add_argument("--protein_weight", type=float, default=0.5, help="concat: weight w of the protein latent, 0 < w < 1.")
# RNA: fine-tuning of the pretrained model
parser.add_argument("--rna_model", default="auto", help="Hugging Face id; auto = novae-human-0 or novae-mouse-0 by organism.")
parser.add_argument("--rna_max_epochs", type=int, default=20)
parser.add_argument("--rna_lr", type=float, default=5e-4)
# protein: new model from scratch
parser.add_argument("--protein_scaling", choices=["novae_quantile", "asinh_nonzero", "arcsinh_cofactor"],
                    default="novae_quantile", help="novae_quantile = novae.data.quantile_scaling (proteins tutorial).")
parser.add_argument("--protein_max_epochs", type=int, default=4)
parser.add_argument("--protein_lr", type=float, default=5e-4)
parser.add_argument("--batch_size", type=int, default=None, help="Novae batch size. Default: min(256, n_cells / 4).")
# swav_head fusion
parser.add_argument("--swav_hidden", type=int, default=256)
parser.add_argument("--swav_out_dim", type=int, default=64)
parser.add_argument("--swav_p_modality_drop", type=float, default=0.5, help="Probability that a view drops one modality.")
parser.add_argument("--swav_lr", type=float, default=1e-3)
parser.add_argument("--swav_max_epochs", type=int, default=100)
parser.add_argument("--swav_patience", type=int, default=10)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()

method_id = METHOD_IDS[args.fusion]
output_path = Path(args.output or f"output/python/{method_id}/prediction.anndata.zarr")
n_clusters = args.n_clusters or None
assert 0 < args.protein_weight < 1, f"--protein_weight must be strictly between 0 and 1, got {args.protein_weight}"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
t0 = time.time()


def check_entropy(name, info):
  entropy = info.get(f"{name}_final_entropy")
  if entropy is not None and entropy >= ENTROPY_OK:
    print(f"  WARNING: {name} training ended at entropy {entropy:.2f} (>= {ENTROPY_OK}): the model may have collapsed",
          flush=True)


nh.seed_everything(args.seed)
print(f"Reading input file ({args.device})", flush=True)
rna, prot, info = nh.load_inputs(args.input, args.table_rna, args.table_protein, args.micrometers_per_unit)
print(f"  {info['dataset_id']}: RNA {rna.shape}, protein {prot.shape}", flush=True)
radius = args.radius or nh.auto_radius(rna.obsm["spatial"])

model_name = args.rna_model
if model_name in ("", "auto"):
  model_name = nh.DEFAULT_MODELS.get(info["organism"] or "homo_sapiens", nh.DEFAULT_MODELS["homo_sapiens"])
print(f"RNA: fine-tuning {model_name}", flush=True)
rna_emb, rna_info, _ = nh.rna_branch(
  rna, radius, model_name, args.device, max_epochs=args.rna_max_epochs, lr=args.rna_lr, batch_size=args.batch_size,
)
print(f"  {rna_info.get('rna_mode')}, {rna_info.get('rna_epochs', 0)} epochs, "
      f"final entropy {rna_info.get('rna_final_entropy')}", flush=True)
check_entropy("rna", rna_info)

print(f"Protein: training a new Novae model ({args.protein_scaling})", flush=True)
nh.seed_everything(args.seed)
prot_emb, prot_info, _ = nh.protein_branch(
  prot, rna.obsm["spatial"], radius, args.device, scaling=args.protein_scaling, max_epochs=args.protein_max_epochs,
  lr=args.protein_lr, batch_size=args.batch_size,
)
print(f"  {prot_info['protein_n_used']} proteins, {prot_info.get('protein_epochs', 0)} epochs, "
      f"final entropy {prot_info.get('protein_final_entropy')}", flush=True)
check_entropy("protein", prot_info)

print(f"Fusing the two latents ({args.fusion})", flush=True)
nh.seed_everything(args.seed)
if args.fusion == "concat":
  joint, fusion_info = nh.joint_embedding(rna_emb, prot_emb, args.protein_weight), {"protein_weight": args.protein_weight}
else:
  joint, fusion_info = novae_fusion.swav_head(
    rna_emb, prot_emb, args.seed, n_prototypes=args.n_prototypes, out_dim=args.swav_out_dim, hidden=args.swav_hidden,
    p_modality_drop=args.swav_p_modality_drop, lr=args.swav_lr, max_epochs=args.swav_max_epochs,
    patience=args.swav_patience,
  )
  print(f"  {fusion_info['epochs']} epochs, loss {fusion_info['final_loss']:.2f} "
        f"(ln K = {fusion_info['loss_ln_K']:.2f} means nothing learned), entropy {fusion_info['final_entropy']:.2f}",
        flush=True)
  check_entropy("swav", {"swav_final_entropy": fusion_info["final_entropy"]})

print("Assigning niches on the prototypes", flush=True)
label_pred, niche_info = novae_fusion.assign_niches(joint, fusion_info, n_clusters, args.resolution, args.n_prototypes,
                                                    args.seed)
print(f"  {niche_info}", flush=True)
print(f"  niche sizes: {pd.Series(label_pred).value_counts().tolist()}", flush=True)

print("Writing output file", flush=True)
params = {
  **{k: v for k, v in vars(args).items() if k not in ("input", "output")},
  **rna_info, **prot_info, **niche_info,
  **{f"fusion_{k}": v for k, v in fusion_info.items() if k != "prototypes"},
  "radius_used": float(radius),
  "micrometers_per_unit_used": info["micrometers_per_unit"],
  "seconds": round(time.time() - t0, 1),
}
output = ad.AnnData(
  obs=pd.DataFrame({"label_pred": label_pred.astype(str), "cell_id": rna.obs_names}, index=rna.obs_names),
  obsm={"X_novae": joint.astype(np.float32), "X_novae_rna": rna_emb.astype(np.float32),
        "X_novae_protein": prot_emb.astype(np.float32)},
  uns={
    "dataset_id": info["dataset_id"],
    "normalization_id": "novae",  # RNA: normalize_total + log1p (Novae); protein: novae.data.quantile_scaling
    "method_id": method_id,
    "method_params": json.dumps(params, default=str),
  },
)
output_path.parent.mkdir(parents=True, exist_ok=True)
output.write_zarr(output_path)
print(f"Wrote {output_path} in {time.time() - t0:.0f}s", flush=True)
