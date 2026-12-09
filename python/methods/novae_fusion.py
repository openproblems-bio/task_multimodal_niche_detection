"""Cross-modal SwAV head: an alternative to joining the RNA and protein Novae latents by concatenation.

A small MLP maps [R, P] (the two unit-norm latents side by side) to one 64-d joint embedding and is
trained with Novae's own SwAV objective (swapped prediction over learnable prototypes, Sinkhorn codes)
between two augmented views of each cell. The augmentation drops a whole modality at random
(p = 0.5), so RNA alone and protein alone must both predict the codes of the joint view.
Niches then follow a trained Novae model: cell -> closest learned prototype -> prototype tree cut.
"""
from __future__ import annotations

import time

import numpy as np

import novae_helpers as nh


def swav_head(
    R: np.ndarray,
    P: np.ndarray,
    seed: int = 0,
    n_prototypes: int = 512,
    out_dim: int = 64,
    hidden: int = 256,
    temperature: float = 0.1,
    sinkhorn_eps: float = 0.05,
    sinkhorn_iters: int = 3,
    p_modality_drop: float = 0.5,
    feature_drop: float = 0.2,
    noise_std: float = 0.05,
    lr: float = 1e-3,
    batch_size: int = 256,
    max_epochs: int = 100,
    patience: int = 10,
    min_delta: float = 1e-3,
) -> tuple[np.ndarray, dict]:
    """Joint MLP encoder on [R, P] trained with Novae's SwAV swapped prediction between two augmented views.

    The augmentation drops a whole modality (p=0.5) plus random features and adds noise, so each
    modality alone must predict the codes of the joint view. Returns the joint embedding (unit norm);
    info["prototypes"] holds the learned prototypes for the Novae-style niche assignment.
    """
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.tensor(np.hstack([nh.l2norm(R), nh.l2norm(P)]), dtype=torch.float32, device=dev)
    d_r = R.shape[1]
    n = X.shape[0]
    K = int(min(n_prototypes, max(2, n // 2)))

    enc = torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], hidden), torch.nn.LayerNorm(hidden), torch.nn.GELU(), torch.nn.Linear(hidden, out_dim)
    ).to(dev)
    protos = torch.nn.Parameter(F.normalize(torch.randn(K, out_dim, device=dev), dim=1))
    opt = torch.optim.Adam(list(enc.parameters()) + [protos], lr=lr)

    def augment(x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        drop = torch.rand(x.shape[0], device=dev) < p_modality_drop
        which = torch.rand(x.shape[0], device=dev) < 0.5  # True: drop RNA, False: drop protein
        x[drop & which, :d_r] = 0
        x[drop & ~which, d_r:] = 0
        x = x * (torch.rand_like(x) > feature_drop)
        return x + noise_std * torch.randn_like(x)

    @torch.no_grad()
    def sinkhorn(scores: torch.Tensor) -> torch.Tensor:  # as novae SwavHead.sinkhorn
        Q = torch.exp(scores / sinkhorn_eps)
        Q /= Q.sum()
        B, Kq = Q.shape
        for _ in range(sinkhorn_iters):
            Q /= Q.sum(dim=0, keepdim=True)
            Q /= Kq
            Q /= Q.sum(dim=1, keepdim=True)
            Q /= B
        return Q / Q.sum(dim=1, keepdim=True)

    history, best, wait, t0 = [], np.inf, 0, time.time()
    bs = int(min(batch_size, max(8, n // 4)))
    for epoch in range(max_epochs):
        enc.train()
        perm = torch.tensor(rng.permutation(n), device=dev)
        losses, ents = [], []
        for start in range(0, n - bs + 1, bs):  # drop_last, as novae
            xb = X[perm[start : start + bs]]
            with torch.no_grad():
                protos.data = F.normalize(protos.data, dim=1)
            z1, z2 = (F.normalize(enc(augment(xb)), dim=1) for _ in range(2))
            s1, s2 = z1 @ protos.T, z2 @ protos.T
            q1, q2 = sinkhorn(s1.detach()), sinkhorn(s2.detach())
            lp1, lp2 = F.log_softmax(s1 / temperature, dim=1), F.log_softmax(s2 / temperature, dim=1)
            loss = -0.5 * ((q1 * lp2).sum(dim=1).mean() + (q2 * lp1).sum(dim=1).mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
            with torch.no_grad():  # mean per-cell entropy of the prototype assignment, / log K (1 = uniform)
                p = lp1.exp()
                ents.append((-(p * lp1).sum(dim=1).mean() / np.log(K)).item())
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "entropy": float(np.mean(ents))})
        if history[-1]["loss"] < best - min_delta:
            best, wait = history[-1]["loss"], 0
        else:
            wait += 1
            if wait >= patience:
                break

    enc.eval()
    with torch.no_grad():
        Z = F.normalize(enc(X), dim=1).cpu().numpy()
        C = F.normalize(protos, dim=1).cpu().numpy()
    info = {
        "device": str(dev),
        "n_prototypes": K,
        "batch_size": bs,
        "epochs": len(history),
        "final_loss": history[-1]["loss"],
        "final_entropy": history[-1]["entropy"],
        "loss_ln_K": float(np.log(K)),
        "history": history,
        "train_seconds": round(time.time() - t0, 1),
        "prototypes": C,  # removed before json dump
    }
    return Z.astype(np.float32), info


def assign_niches(
    emb: np.ndarray, info: dict, n_niches: int | None, resolution: float = 1.0, n_prototypes: int = 512, seed: int = 0
) -> tuple[np.ndarray, dict]:
    """Novae-style niches on a fused embedding. Returns labels N0.. (N0 = largest) and assignment info.

    If the strategy learned its own prototypes (info["prototypes"], swav_head), cells are assigned to
    them as in a trained Novae model: leaves = nearest learned prototype, then the prototype tree is cut
    at n_niches (or Leiden on the prototypes when n_niches is None). Otherwise, as the component:
    k-means prototypes on the embedding, then the same tree cut / Leiden (novae_helpers.joint_niches).
    """
    C = info.get("prototypes")
    if C is None:
        return nh.joint_niches(emb, n_niches, resolution, n_prototypes, seed)
    leaves = nh.assign_leaves(emb, C)
    a_info = {"n_prototypes_used": int(len(C)), "n_leaves_used": int(len(np.unique(leaves)))}
    if n_niches and a_info["n_leaves_used"] < n_niches:  # collapse: too few prototypes used for n_niches
        labels, k_info = nh.joint_niches(emb, n_niches, resolution, n_prototypes, seed)
        return labels, {**a_info, **k_info, "niche_assignment": "kmeans_prototype_tree_fallback"}
    if n_niches:
        dom, level = nh.tree_domains(nh.prototype_tree_levels(C), leaves, int(n_niches))
        a_info.update(niche_assignment="learned_prototype_tree", tree_level=int(level))
    else:
        dom = nh.leiden_domains(C, leaves, resolution, seed)
        a_info.update(niche_assignment="learned_prototype_leiden", resolution=float(resolution))
    return nh.relabel_by_size(dom), a_info
