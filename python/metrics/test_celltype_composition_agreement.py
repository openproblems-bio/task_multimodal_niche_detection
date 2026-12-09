"""Toy tests of celltype_composition_agreement.py, where the answer is known.

Run from the root of the repository: python python/metrics/test_celltype_composition_agreement.py

Layout: a 60 x 60 grid of cells cut into 3 vertical bands (true niches), each with its own cell-type mix over
4 cell types. Methods:
- truth, and truth with other niche names: identical niches -> exactly 1, whatever the names;
- truth with one band split in two halves (same composition): splits are not penalised -> about 1;
- truth with two bands merged: lower than the split;
- random labels per cell: about 0;
- random tiles (the floor): between random labels and truth.
Also: the score is symmetric, and load() reads standard method outputs (obs cell_id, niche_id or label_pred,
cell_type, obsm spatial), keeping only the cells shared by all methods.
"""

import sys
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent))
from celltype_composition_agreement import agreement, load, random_tiles, score_all  # noqa: E402

rng = np.random.default_rng(0)
side = 60
gx, gy = np.meshgrid(np.arange(side), np.arange(side))
coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(float) * 10
band = np.digitize(gx.ravel(), [20, 40])  # 0, 1, 2
mixes = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.25, 0.25, 0.4, 0.1]])
types = np.array(["Tumor", "T cell", "Macrophage", "Endothelial"])
cell_type = np.array([rng.choice(types, p=mixes[b]) for b in band])

truth = np.char.add("N", band.astype(str))
renamed = np.array(["X2", "X0", "X1"])[band]
split = np.where((band == 0) & (gy.ravel() < 30), "N3", truth)
merged = np.where(band == 1, "N0", truth)
random = rng.integers(0, 3, band.size).astype(str)

cases = {"renamed": renamed, "split": split, "merged": merged, "random": random,
         "random tiles": random_tiles(coords, 3, tile_cells=100, seed=0)}
res = pd.DataFrame({n: agreement(truth, lab, cell_type)[0] for n, lab in cases.items()}).T
print(res[["k_A", "k_B", "adj_AB", "adj_BA", "agreement", "ARI"]].round(3).to_string())

assert abs(res.loc["renamed", "agreement"] - 1) < 1e-9
assert res.loc["split", "agreement"] > 0.9
assert res.loc["merged", "agreement"] < res.loc["split", "agreement"] - 0.1
assert res.loc["random", "agreement"] < 0.1
assert res.loc["random", "agreement"] < res.loc["random tiles", "agreement"] < res.loc["renamed", "agreement"]
ab = agreement(truth, merged, cell_type)[0]["agreement"]
ba = agreement(merged, truth, cell_type)[0]["agreement"]
assert abs(ab - ba) < 1e-12

pairs, matrix, per, floors = score_all({"truth": truth, "split": split, "random": random}, cell_type, coords,
                                       n_random=3)
assert np.allclose(matrix.to_numpy(), matrix.to_numpy().T) and np.allclose(np.diag(matrix), 1)
assert floors["truth"]["mean"] < matrix.loc["truth", "split"]
assert set(per.columns) >= {"niche", "best_twin", "adj", "method", "other"}

# load(): standard outputs, niche_id vs label_pred, one method missing some cells
with tempfile.TemporaryDirectory() as tmp:
  ids = np.array([f"cell{i}" for i in range(band.size)])
  a = ad.AnnData(obs=pd.DataFrame({"cell_id": ids, "niche_id": truth, "cell_type": cell_type}, index=ids),
                 obsm={"spatial": coords})
  keep = np.arange(band.size) >= 100
  b = ad.AnnData(obs=pd.DataFrame({"label_pred": split[keep], "cell_type": cell_type[keep]}, index=ids[keep]))
  a.write_h5ad(f"{tmp}/a.h5ad")
  b.write_h5ad(f"{tmp}/b.h5ad")
  cells, niches, ct, xy = load([f"A={tmp}/a.h5ad", f"B={tmp}/b.h5ad"])
  assert len(cells) == band.size - 100 and xy.shape == (len(cells), 2)
  assert (niches["A"] == truth[keep]).all() and (niches["B"] == split[keep]).all() and (ct == cell_type[keep]).all()
  assert np.allclose(xy, coords[keep])
print("all toy tests passed")
