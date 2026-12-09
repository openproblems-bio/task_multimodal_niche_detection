"""Helpers of python/methods/novae_niches.py (Novae niche detection on RNA + protein).

Pipeline:
  1. RNA     : pretrained Novae model, fine-tuned on the slide            -> 64-d neighbourhood latent
  2. protein : new Novae model trained from scratch on the protein panel  -> 64-d neighbourhood latent
  3. joint   : per-cell L2-normalised latents, concatenated with weights sqrt(1-w), sqrt(w)
               (unit vectors; joint cosine = (1-w) cos_rna + w cos_protein); or the SwAV head of
               novae_fusion.py
  4. niches  : Novae's own domain assignment, re-run in the joint space: k-means prototypes on the
               unit sphere (SwavHead.update_kmeans_prototypes), leaf = closest prototype
               (Novae._compute_leaves), then the prototypes are grouped - hierarchical tree cut at
               n_niches (SwavHead.hierarchical_clustering + find_level) or Leiden on the prototypes
               (SwavHead.leiden_clustering). Cells are never clustered directly.
"""

from __future__ import annotations

import json
import logging
import random
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA

log = logging.getLogger("novae_method")

RNA_TABLE_CANDIDATES = ("table", "RNA", "rna", "gex", "GEX")
PROTEIN_TABLE_CANDIDATES = ("protein", "ADT", "adt", "prot")
ID_COLUMNS = ("cell_id", "spot_name", "spot_id", "spot_index", "cell_index")
DEFAULT_MODELS = {"homo_sapiens": "prism-oncology/novae-human-0", "mus_musculus": "prism-oncology/novae-mouse-0"}
MIN_KNOWN_GENES = 20  # novae.Nums.MIN_GENES
NOVAE_BATCH_SIZE = 256  # novae default; batches are drop_last, so smaller slides need a smaller batch
EPS = 1e-12


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import lightning as L

        L.seed_everything(seed, workers=True, verbose=False)
    except ImportError:
        pass


def _dense(X) -> np.ndarray:
    return X.toarray() if sparse.issparse(X) else np.asarray(X)


def l2norm(Z: np.ndarray) -> np.ndarray:
    Z = np.asarray(Z, dtype=np.float64)
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + EPS)


# ----------------------------------------------------------------------------------------- input
def _root_attrs(store: Path) -> dict:
    meta = store / "zarr.json"
    if meta.exists():  # zarr v3
        return {k: v for k, v in json.loads(meta.read_text()).get("attributes", {}).items() if k != "spatialdata_attrs"}
    zattrs = store / ".zattrs"  # zarr v2
    return json.loads(zattrs.read_text()) if zattrs.exists() else {}


def _pick_table(store: Path, requested: str | None, candidates: tuple[str, ...], kind: str) -> str:
    available = sorted(p.name for p in (store / "tables").iterdir() if p.is_dir())
    if requested:
        assert requested in available, f"{kind} table '{requested}' not found; available: {available}"
        return requested
    for name in candidates:
        if name in available:
            return name
    raise ValueError(f"No {kind} table found among {available}; pass --{kind}_table")


def _raw_matrix(adata: ad.AnnData, kind: str):
    """Raw values: layers["counts"] if present, else X (some stores have an unreadable/empty X)."""
    for key in ("counts", "raw_counts"):
        if key in adata.layers and adata.layers[key] is not None:
            return adata.layers[key]
    assert adata.X is not None, f"{kind} table has neither a 'counts' layer nor X"
    return adata.X


def _ids_only(adata: ad.AnnData) -> ad.AnnData:
    """Drop every obs column except id-like ones, so that labels can never leak into the method."""
    keep = [c for c in adata.obs.columns if c in ID_COLUMNS]
    adata.obs = adata.obs[keep].copy()
    return adata


def load_inputs(
    path: str,
    rna_table: str | None = None,
    protein_table: str | None = None,
    micrometers_per_unit: float | None = None,
) -> tuple[ad.AnnData, ad.AnnData, dict]:
    """Read a SpatialData zarr (tables only, no spatialdata dependency).

    Returns (rna, protein, info) with rna/protein aligned on the RNA cell ids, raw values in X,
    coordinates in microns in rna.obsm["spatial"], and info = {dataset_id, organism, mpu, ...}.
    """
    store = Path(path)
    attrs = _root_attrs(store)
    t_rna = _pick_table(store, rna_table, RNA_TABLE_CANDIDATES, "rna")
    t_prot = _pick_table(store, protein_table, PROTEIN_TABLE_CANDIDATES, "protein")
    rna_raw = ad.read_zarr(store / "tables" / t_rna)
    prot_raw = ad.read_zarr(store / "tables" / t_prot)
    log.info(f"RNA table '{t_rna}' {rna_raw.shape}, protein table '{t_prot}' {prot_raw.shape}")

    # Rebuild clean objects (raw values, ids, coordinates only). Do not mutate the loaded tables:
    # spatialdata-io tables can carry a layer keyed `None`, which anndata aliases to X.
    rna_X = _raw_matrix(rna_raw, "RNA")
    rna_var = pd.DataFrame(index=(rna_raw.var["feature_name"] if "feature_name" in rna_raw.var else rna_raw.var_names).astype(str))
    rna = ad.AnnData(rna_X, obs=rna_raw.obs.copy(), var=rna_var, uns=dict(rna_raw.uns))
    rna.obsm["spatial"] = np.asarray(rna_raw.obsm["spatial"])
    rna.var_names_make_unique()
    prot = ad.AnnData(_raw_matrix(prot_raw, "protein"), obs=prot_raw.obs.copy(), var=pd.DataFrame(index=prot_raw.var_names.astype(str)))

    # align protein to RNA cell ids
    rna.obs_names = rna.obs_names.astype(str)
    prot.obs_names = prot.obs_names.astype(str)
    common = rna.obs_names.intersection(prot.obs_names)
    if len(common) < 0.95 * rna.n_obs:
        for col in ID_COLUMNS:  # fall back to an explicit id column present in both
            if col in rna.obs and col in prot.obs:
                rna.obs_names = rna.obs[col].astype(str).values
                prot.obs_names = prot.obs[col].astype(str).values
                common = rna.obs_names.intersection(prot.obs_names)
                break
    assert len(common) >= 0.95 * rna.n_obs, f"Only {len(common)}/{rna.n_obs} cells matched between RNA and protein"
    if len(common) < rna.n_obs:
        log.warning(f"{rna.n_obs - len(common)} RNA cells have no protein; their protein values are set to 0")
    prot = _reindex_obs(prot, rna.obs_names)

    # coordinates -> microns
    mpu = micrometers_per_unit or attrs.get("micrometers_per_unit")
    xy = np.asarray(rna.obsm["spatial"], dtype=np.float64)[:, :2]
    if mpu is None:
        nn = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
        mpu = 15.0 / nn if nn > 0 else 1.0
        log.warning(f"No micrometers_per_unit: assuming median neighbour distance of 15 µm (scale {mpu:.4g})")
    rna.obsm["spatial"] = xy * float(mpu)

    info = {
        "dataset_id": str(attrs.get("dataset_id") or rna.uns.get("dataset_id") or store.name.split(".")[0]),
        "normalization_id": str(attrs.get("normalization_id") or rna.uns.get("normalization_id") or "counts"),
        "organism": attrs.get("dataset_organism") or rna.uns.get("dataset_organism"),
        "micrometers_per_unit": float(mpu),
        "n_niches_hint": attrs.get("n_niches") or rna.uns.get("n_niches"),
        "rna_table": t_rna,
        "protein_table": t_prot,
    }
    rna.uns = {}
    prot.uns = {}
    return _ids_only(rna), _ids_only(prot), info


def _reindex_obs(adata: ad.AnnData, index: pd.Index) -> ad.AnnData:
    pos = pd.Series(np.arange(adata.n_obs), index=adata.obs_names)
    loc = pos.reindex(index)
    X = _dense(adata.X).astype(np.float32)
    out = np.zeros((len(index), adata.n_vars), dtype=np.float32)
    ok = loc.notna().to_numpy()
    out[ok] = X[loc[ok].astype(int).to_numpy()]
    return ad.AnnData(out, obs=pd.DataFrame(index=index), var=adata.var.copy())


# ----------------------------------------------------------------------------------------- graph
def auto_radius(xy_um: np.ndarray) -> float:
    nn = float(np.median(cKDTree(xy_um).query(xy_um, k=2)[0][:, 1]))
    radius = 1.5 * nn if nn > 40 else max(50.0, 4 * nn)  # spots (e.g. Visium 100 µm) vs single cells
    log.info(f"median neighbour distance {nn:.1f} µm -> radius {radius:.1f} µm")
    return radius


def _novae_adata(X, obs_names: pd.Index, var_names: pd.Index, xy_um: np.ndarray, radius: float) -> ad.AnnData:
    """AnnData for Novae with the Delaunay graph (novae.spatial_neighbors, edges pruned at `radius` µm)."""
    import novae

    data = ad.AnnData(X, obs=pd.DataFrame(index=obs_names), var=pd.DataFrame(index=var_names))
    data.obsm["spatial"] = np.asarray(xy_um)
    novae.settings.scale_to_microns = 1.0  # coordinates are already in microns
    novae.spatial_neighbors(data, radius=radius)
    return data


def adjacency(data: ad.AnnData) -> sparse.csr_matrix:
    A = (data.obsp["spatial_distances"] > 0).astype(np.float32).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    log.info(f"graph: mean degree {deg.mean():.2f}, isolated cells {(deg == 0).sum()}")
    return A


def batch_size_for(n_cells: int) -> int:
    """Novae drops incomplete batches: keep >= ~4 batches per epoch on small slides."""
    return int(min(NOVAE_BATCH_SIZE, max(8, n_cells // 4)))


# ----------------------------------------------------------------------------------------- training utils
def _train_kwargs(accelerator: str, logdir: Path) -> dict:
    from lightning.pytorch.loggers import CSVLogger

    return dict(
        accelerator=accelerator,
        num_workers=0,
        logger=CSVLogger(str(logdir), name="novae"),
        log_every_n_steps=1,
        enable_progress_bar=False,
    )


def _training_summary(logdir: Path) -> dict:
    """Per-epoch loss and mean entropy from the lightning CSVLogger directory."""
    files = sorted(Path(logdir).rglob("metrics.csv"))
    if not files:
        return {"epochs": 0}
    m = pd.read_csv(files[-1])
    if "epoch" not in m or m.empty:
        return {"epochs": 0}
    ent = m.groupby("epoch")["train/entropy"].mean() if "train/entropy" in m else pd.Series(dtype=float)
    loss = (
        m.dropna(subset=["train/loss_epoch"]).groupby("epoch")["train/loss_epoch"].last()
        if "train/loss_epoch" in m
        else pd.Series(dtype=float)
    )
    return {
        "epochs": int(m["epoch"].max()) + 1,
        "entropy_per_epoch": [round(float(x), 4) for x in ent.to_numpy()],
        "loss_per_epoch": [round(float(x), 4) for x in loss.to_numpy()],
        "final_entropy": round(float(ent.iloc[-1]), 4) if len(ent) else None,
    }


def _latent(model, data: ad.AnnData, xy_um: np.ndarray, accelerator: str) -> np.ndarray:
    model.compute_representations(data, accelerator=accelerator, num_workers=0)
    Z = np.asarray(data.obsm["novae_latent"], dtype=np.float32)
    valid = data.obs["neighborhood_valid"].to_numpy(bool)
    return impute_invalid(Z, valid, xy_um), int((~valid).sum())


def _native_domains(model, data: ad.AnnData, n_domains: int | None, resolution: float) -> np.ndarray | None:
    """The model's own `assign_domains` (one modality only; reported for inspection, not the niches)."""
    try:
        if n_domains:
            try:
                key = model.assign_domains(data, n_domains=int(n_domains))
            except ValueError:  # no tree level with exactly n_domains among the used leaves
                key = model.assign_domains(data, level=int(n_domains))
        else:
            key = model.assign_domains(data, resolution=resolution)
        return data.obs[key].astype(str).to_numpy()
    except Exception as e:  # diagnostics must never break the run
        log.warning(f"native assign_domains failed: {type(e).__name__}: {e}")
        return None


def impute_invalid(Z: np.ndarray, valid: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Give cells without a valid Novae neighbourhood the embedding of their nearest valid cell."""
    if valid.all() or not valid.any():
        return Z
    _, idx = cKDTree(xy[valid]).query(xy[~valid], k=1)
    Z = Z.copy()
    Z[~valid] = Z[valid][idx]
    return Z


# ----------------------------------------------------------------------------------------- RNA branch
def _known_genes(model, var_names: pd.Index) -> int:
    vocab = set(model.cell_embedder.gene_names) if model.cell_embedder is not None else set()
    return int(np.isin(var_names.str.lower(), list(vocab)).sum())


def rna_branch(
    rna: ad.AnnData,
    radius: float,
    model_name: str,
    accelerator: str,
    n_domains: int | None = None,
    resolution: float = 1.0,
    max_epochs: int = 20,
    lr: float = 5e-4,
    reference: str | None = None,
    min_delta: float = 0.05,
    patience: int = 4,
    batch_size: int | None = None,
    logdir: Path | None = None,
    n_hops_fallback: int = 2,
) -> tuple[np.ndarray, dict, np.ndarray | None]:
    """Pretrained Novae fine-tuned on this slide (main_usage tutorial, option 2) -> (latent, info, native domains).

    `fine_tune` keeps the pretrained gene embeddings frozen and re-learns the encoder and the prototypes.
    Fallback: if the pretrained vocabulary knows < 20 genes (e.g. simulated numeric gene names), fine-tuning is
    impossible and a graph-smoothed RNA PCA is used instead (flagged as `rna_fallback`).
    """
    import novae

    xy = rna.obsm["spatial"]
    data = _novae_adata(sparse.csr_matrix(_dense(rna.X).astype(np.float32)), rna.obs_names, rna.var_names, xy, radius)
    model = novae.Novae.from_pretrained(model_name)
    n_known = _known_genes(model, rna.var_names)
    info = {"rna_model": model_name, "rna_known_genes": n_known, "rna_fallback": False, "rna_mode": "fine_tune"}
    if n_known < MIN_KNOWN_GENES:
        log.warning(f"Only {n_known} genes known by {model_name}: RNA fallback (graph-smoothed PCA), no fine-tuning")
        info.update(rna_fallback=True, rna_mode="fallback_pca")
        return rna_fallback_embedding(rna, adjacency(data), n_hops_fallback), info, None

    novae.settings.auto_preprocessing = True  # tutorial default: normalize_total + log1p, gene selection
    bs = batch_size or batch_size_for(rna.n_obs)
    model.hparams.batch_size = bs  # read by the datamodule at fit time
    logdir = Path(logdir or tempfile.mkdtemp(prefix="novae_rna_"))
    model.fine_tune(
        data, reference=reference, max_epochs=max_epochs, lr=lr, min_delta=min_delta, patience=patience,
        **_train_kwargs(accelerator, logdir),
    )
    Z, n_invalid = _latent(model, data, xy, accelerator)
    info.update({"rna_batch_size": bs, "rna_invalid_cells": n_invalid})
    info.update({f"rna_{k}": v for k, v in _training_summary(logdir).items()})
    return Z, info, _native_domains(model, data, n_domains, resolution)


def rna_fallback_embedding(rna: ad.AnnData, A: sparse.csr_matrix, n_hops: int, n_comps: int = 30) -> np.ndarray:
    data = ad.AnnData(sparse.csr_matrix(_dense(rna.X).astype(np.float32)))
    sc.pp.normalize_total(data)
    sc.pp.log1p(data)
    if data.n_vars > 2000:
        sc.pp.highly_variable_genes(data, n_top_genes=2000, subset=True)
    X = _dense(data.X)
    sd = X.std(0)
    X = (X[:, sd > 1e-8] - X[:, sd > 1e-8].mean(0)) / sd[sd > 1e-8]
    X = neighbourhood_mean(X, A, n_hops)
    n = max(1, min(n_comps, X.shape[0] - 1, X.shape[1]))
    return X.astype(np.float32) if n >= X.shape[1] else PCA(n_components=n, random_state=0).fit_transform(X).astype(np.float32)


def neighbourhood_mean(X: np.ndarray, A: sparse.csr_matrix, n_hops: int) -> np.ndarray:
    """Mean of X over each cell's <= n_hops neighbourhood (self included)."""
    reach = A + sparse.identity(A.shape[0], format="csr", dtype=np.float32)
    hop = reach.copy()
    for _ in range(n_hops - 1):
        reach = ((reach @ hop) > 0).astype(np.float32)
    reach = sparse.diags(1.0 / np.asarray(reach.sum(1)).ravel()) @ reach
    return np.asarray(reach @ X)


# ----------------------------------------------------------------------------------------- protein branch
def scale_protein(X: np.ndarray, method: str, cofactor: float = 5.0) -> np.ndarray:
    """Per-protein arcsinh scaling. `novae_quantile` = novae.data.quantile_scaling: asinh(x / (5 * Q20(x)))."""
    X = np.clip(np.asarray(X, dtype=np.float64), 0, None)
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        x = X[:, j]
        if method == "novae_quantile":  # identical to novae.data.quantile_scaling (no clipping)
            c = 5 * np.quantile(x, 0.2)
            c = c if c > 0 else x.max() + 1e-8
        elif method == "asinh_nonzero":  # Q20 of the non-zero values: zero-inflated, background-subtracted panels
            x = np.minimum(x, np.quantile(x, 0.999))
            pos = x[x > 0]
            c = 5 * np.quantile(pos, 0.2) if pos.size else 1.0
        elif method == "arcsinh_cofactor":
            c = cofactor
        else:
            raise ValueError(method)
        out[:, j] = np.arcsinh(x / max(c, 1e-8))
    return out


def protein_branch(
    prot: ad.AnnData,
    xy_um: np.ndarray,
    radius: float,
    accelerator: str,
    n_domains: int | None = None,
    resolution: float = 1.0,
    scaling: str = "novae_quantile",
    cofactor: float = 5.0,
    max_epochs: int = 4,
    lr: float = 5e-4,
    min_delta: float = 0.05,
    patience: int = 4,
    embedding_size: int | None = None,
    batch_size: int | None = None,
    logdir: Path | None = None,
    model_kwargs: dict | None = None,
) -> tuple[np.ndarray, dict, np.ndarray | None]:
    """New Novae model trained from scratch on the proteins (proteins tutorial) -> (latent, info, native domains).

    Tutorial recipe: auto_preprocessing off, quantile_scaling, embedding_size = n_proteins - 1 (PCA-initialised
    protein embeddings), fit(max_epochs=4), compute_representations.
    """
    import novae

    X = _dense(prot.X).astype(np.float64)
    keep = X.std(0) > 0  # constant proteins carry no information and break the PCA init
    scaled = scale_protein(X[:, keep], scaling, cofactor).astype(np.float32)
    data = _novae_adata(scaled, prot.obs_names, prot.var_names[keep], xy_um, radius)
    novae.settings.auto_preprocessing = False  # tutorial: no normalize_total / log1p on protein intensities
    bs = batch_size or batch_size_for(prot.n_obs)
    emb = int(embedding_size or max(2, data.n_vars - 1))
    model = novae.Novae(data, **{"embedding_size": emb, "batch_size": bs, **(model_kwargs or {})})
    logdir = Path(logdir or tempfile.mkdtemp(prefix="novae_protein_"))
    model.fit(max_epochs=max_epochs, lr=lr, min_delta=min_delta, patience=patience, **_train_kwargs(accelerator, logdir))
    Z, n_invalid = _latent(model, data, xy_um, accelerator)
    info = {
        "protein_mode": "novae_from_scratch",
        "protein_scaling": scaling,
        "protein_n_used": int(data.n_vars),
        "protein_embedding_size": emb,
        "protein_batch_size": bs,
        "protein_invalid_cells": n_invalid,
        **{f"protein_{k}": v for k, v in _training_summary(logdir).items()},
    }
    return Z, info, _native_domains(model, data, n_domains, resolution)


# ----------------------------------------------------------------------------------------- joint niches (option A)
def joint_embedding(rna_emb: np.ndarray, prot_emb: np.ndarray, protein_weight: float) -> np.ndarray:
    """Unit-norm joint vectors: cos(x_i, x_j) = (1 - w) cos_rna(i, j) + w cos_protein(i, j)."""
    w = float(protein_weight)
    assert 0 < w < 1, f"protein_weight must be strictly between 0 and 1, got {w}"
    return np.hstack([np.sqrt(1 - w) * l2norm(rna_emb), np.sqrt(w) * l2norm(prot_emb)]).astype(np.float32)


def kmeans_prototypes(X: np.ndarray, n_prototypes: int, seed: int) -> np.ndarray:
    """As novae SwavHead.update_kmeans_prototypes: k-means on the L2-normalised latent, centroids renormalised."""
    k = int(min(n_prototypes, max(2, X.shape[0] // 2)))  # novae requires n_cells >= n_prototypes
    centers = KMeans(n_clusters=k, random_state=seed, n_init="auto").fit(l2norm(X)).cluster_centers_
    return l2norm(centers)


def assign_leaves(X: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    """As novae Novae._compute_leaves: argmax of the cosine similarity to the prototypes."""
    return (l2norm(X) @ prototypes.T).argmax(axis=1)


def prototype_tree_levels(prototypes: np.ndarray) -> np.ndarray:
    """As novae SwavHead.hierarchical_clustering: row i = cluster of every prototype after i merges."""
    K = len(prototypes)
    clustering = AgglomerativeClustering(
        n_clusters=None, distance_threshold=0, compute_full_tree=True, metric="cosine", linkage="average"
    ).fit(prototypes)
    levels = np.zeros((K, K), dtype=np.int64)
    levels[0] = np.arange(K)
    for i, (a, b) in enumerate(clustering.children_):
        clusters = levels[i]
        levels[i + 1] = clusters
        levels[i + 1, np.where((clusters == a) | (clusters == b))] = K + i
    return levels


def tree_domains(levels: np.ndarray, leaves: np.ndarray, n_domains: int) -> tuple[np.ndarray, int]:
    """As novae SwavHead.find_level + map_leaves_domains: cut the tree where the *used* leaves form n_domains groups.

    Each merge reduces the number of groups among the used leaves by at most one, so every value between
    1 and the number of used leaves is reached exactly.
    """
    used = np.unique(leaves)
    n_domains = int(min(n_domains, len(used)))
    sub = levels[:, used]
    for level in range(1, levels.shape[0] + 1):
        if len(np.unique(sub[-level])) == n_domains:
            return levels[-level][leaves], level
    raise RuntimeError(f"no tree level with {n_domains} domains")  # unreachable


def leiden_domains(prototypes: np.ndarray, leaves: np.ndarray, resolution: float, seed: int) -> np.ndarray:
    """As novae SwavHead.leiden_clustering: PCA -> kNN graph -> Leiden on the prototypes, mapped to the cells."""
    proto = ad.AnnData(prototypes.astype(np.float32))
    sc.pp.pca(proto, n_comps=min(50, proto.n_obs - 1, proto.n_vars - 1))
    sc.pp.neighbors(proto, n_neighbors=min(15, proto.n_obs - 1), random_state=seed)
    sc.tl.leiden(proto, flavor="igraph", n_iterations=2, resolution=resolution, random_state=seed)
    return proto.obs["leiden"].cat.codes.to_numpy()[leaves]


def joint_niches(
    X: np.ndarray, n_niches: int | None, resolution: float, n_prototypes: int, seed: int
) -> tuple[np.ndarray, dict]:
    """Novae's domain assignment re-run in the joint space. Returns niche labels N0.. (N0 = largest) and info."""
    prototypes = kmeans_prototypes(X, n_prototypes, seed)
    leaves = assign_leaves(X, prototypes)
    info = {"n_prototypes_used": int(len(prototypes)), "n_leaves_used": int(len(np.unique(leaves)))}
    if n_niches:
        domains, level = tree_domains(prototype_tree_levels(prototypes), leaves, int(n_niches))
        info.update(niche_assignment="prototype_tree", tree_level=int(level))
    else:
        domains = leiden_domains(prototypes, leaves, resolution, seed)
        info.update(niche_assignment="prototype_leiden", resolution=float(resolution))
    return relabel_by_size(domains), info


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    order = pd.Series(labels).value_counts().index  # N0 = largest niche
    mapping = {old: f"N{new}" for new, old in enumerate(order)}
    return np.array([mapping[x] for x in labels], dtype=object)


# ----------------------------------------------------------------------------------------- output
def make_output(
    cell_ids: pd.Index,
    niche_id: np.ndarray,
    dataset_id: str,
    normalization_id: str,
    method_id: str,
    embeddings: dict[str, np.ndarray],
    extra_obs: dict[str, np.ndarray | None],
    params: dict,
) -> ad.AnnData:
    obs = pd.DataFrame(
        {"cell_id": cell_ids.astype(str), "niche_id": pd.Categorical(niche_id)}, index=cell_ids.astype(str)
    )
    for k, v in extra_obs.items():
        if v is not None:
            obs[k] = pd.Categorical(np.asarray(v, dtype=str))
    out = ad.AnnData(obs=obs)
    for k, v in embeddings.items():
        if v is not None:
            out.obsm[k] = np.asarray(v, dtype=np.float32)
    out.uns["dataset_id"] = dataset_id
    out.uns["normalization_id"] = normalization_id
    out.uns["method_id"] = method_id
    out.uns["method_params"] = json.dumps(params, default=str)  # flat string: h5ad-safe for nested values
    assert out.obs["niche_id"].notna().all()
    return out
