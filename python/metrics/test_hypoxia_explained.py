"""Toy tests of hypoxia_explained.py and of the hypoxia_bins control, where the answer is known.

Run from the root of the repository: python python/metrics/test_hypoxia_explained.py

Layout: a 40 x 40 grid of spots with a hypoxic core (a smooth bump plus noise) away from the centre, so that
k-means blobs do not line up with it. The protein score is the same bump with more noise.

Expected:
- niches = the hypoxic core vs the rest: clearly above 0 in both modalities;
- blobs = k-means on coordinates (the reference itself): exactly 0;
- the hypoxia_bins control: the highest score of all, for its own modality;
- random niches: below 0 (worse than blobs, since hypoxia is smooth);
- a dataset without hypoxia scores: NaN, without error.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parents[1] / "control_methods"))
from hypoxia_bins import bins  # noqa: E402
from hypoxia_explained import blob_labels, score  # noqa: E402

rng = np.random.default_rng(0)
side = 40
gx, gy = np.meshgrid(np.arange(side), np.arange(side))
coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(float) * 100  # Visium: 100 µm apart
bump = np.exp(-((gx.ravel() - 12) ** 2 + (gy.ravel() - 27) ** 2) / 60)
core = np.where(bump > 0.3, "core", "rest")
obs = pd.DataFrame({
  "hypoxia_rna": bump + rng.normal(0, 0.15, bump.size),
  "hypoxia_protein": bump + rng.normal(0, 0.25, bump.size),
  "spatial_domain": core,  # two ground-truth niche types
})

cases = {
  "hypoxic core vs rest": core,
  "blobs (2)": blob_labels(coords, 2).astype(str),
  "hypoxia_bins rna": bins(obs, "rna"),
  "hypoxia_bins protein": bins(obs, "protein"),
  "random (2)": rng.integers(0, 2, bump.size).astype(str),
}
results = pd.DataFrame({name: score(obs, coords, labels) for name, labels in cases.items()}).T
print(results.round(3).to_string())

assert results.loc["hypoxic core vs rest"].min() > 0.1
assert abs(results.loc["blobs (2)", "hypoxia_explained_rna"]) < 1e-9
assert results["hypoxia_explained_rna"].idxmax() == "hypoxia_bins rna"
assert results["hypoxia_explained_protein"].idxmax() == "hypoxia_bins protein"
assert (results.loc["random (2)"] < 0).all()

no_hypoxia = score(obs[["spatial_domain"]], coords, core)
assert all(np.isnan(v) for v in no_hypoxia.values())
assert (bins(obs[["spatial_domain"]], "both") == core).all()
print("all toy tests passed")
