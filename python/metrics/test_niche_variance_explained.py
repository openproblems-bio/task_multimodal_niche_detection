"""Toy tests of niche_variance_explained.py, where the answer is known.

Run from the root of the repository: python python/metrics/test_niche_variance_explained.py

Layout: a 60 x 60 grid of cells cut into 2 x 2 quadrants, coloured like a checkerboard with two niche types
(A B / B A), so each type is two separate patches. Modality 1 carries the niche type (type mean + noise);
modality 2 is pure noise.

Expected:
- true types: high score in modality 1, about 0 in modality 2;
- blobs = k-means on coordinates (the reference itself): exactly 0;
- each quadrant its own type (4 types; correct but splits each type into its patches): about 0, because 4 compact
  blobs explain the same; the metric rewards finding that distant patches are the same niche type;
- random types: about 0 here (blobs explain nothing in a checkerboard); below 0 on real tissue.
"""

import sys
from pathlib import Path

import numpy as np


sys.path.append(str(Path(__file__).parent))
from niche_variance_explained import blob_labels, calibrated, neighbourhood_mean, variance_explained  # noqa: E402

rng = np.random.default_rng(0)
side = 60
gx, gy = np.meshgrid(np.arange(side), np.arange(side))
coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(float) * 10  # 10 µm apart
quadrant = (gx.ravel() >= side // 2) * 2 + (gy.ravel() >= side // 2)
truth = np.array([0, 1, 1, 0])[quadrant]  # checkerboard

signal = np.where(truth[:, None] == 1, 1.0, -1.0) * np.ones((1, 5)) + rng.normal(0, 2, (len(coords), 5))
noise = rng.normal(0, 1, (len(coords), 5))


def score(Y, labels):
  r2_blobs = variance_explained(Y, blob_labels(coords, len(np.unique(labels))))
  return calibrated(variance_explained(Y, labels), r2_blobs)


Y1, Y2 = (neighbourhood_mean(coords, X, 15) for X in (signal, noise))
results = {
  "truth": (score(Y1, truth), score(Y2, truth)),
  "blobs": (score(Y1, blob_labels(coords, 2)), score(Y2, blob_labels(coords, 2))),
  "quadrants": (score(Y1, quadrant), score(Y2, quadrant)),
  "random": (score(Y1, rng.integers(0, 2, len(coords))), score(Y2, rng.integers(0, 2, len(coords)))),
}
for name, (s1, s2) in results.items():
  print(f"{name:10s} modality 1 {s1:+.3f}   modality 2 {s2:+.3f}")

# best possible R^2 with noise sd 2 averaged over 15 cells: 1 / (1 + 4/15) = 0.79 (a bit less at the borders)
assert 0.7 < results["truth"][0] < 0.8
assert abs(results["truth"][1]) < 0.1
assert results["blobs"] == (0.0, 0.0)
assert abs(results["quadrants"][0]) < 0.1
# random types explain nothing; here 2 blobs also explain nothing (checkerboard), so random is about 0.
# On real tissue, where blobs explain a lot, random types score below 0.
assert abs(results["random"][0]) < 0.05 and abs(results["random"][1]) < 0.05
# R^2 itself: a single niche type explains nothing
assert variance_explained(Y1, np.zeros(len(coords))) == 0
print("All toy checks passed")
