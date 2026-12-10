"""Toy checks of the control methods: python python/control_methods/test_control_methods.py"""

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from neighbourhood_kmeans import neighbourhood_kmeans
from random_labels import random_labels
from pathway_kmeans import pathway_kmeans
from pathway_specificity import pathway_specificity  # importable once pathway_kmeans has added python/metrics
from true_labels import true_labels

rng = np.random.default_rng(0)

# a 60 x 60 grid in a 2 x 2 checkerboard of two niche types (A B / B A); only modality 1 tells them apart
x, y = np.meshgrid(np.arange(60), np.arange(60))
coords = np.c_[x.ravel(), y.ravel()].astype(float)
truth = np.where((coords[:, 0] < 30) == (coords[:, 1] < 30), "A", "B")
signal = rng.normal(size=(2, 5)) * 2
modality1 = signal[(truth == "B").astype(int)] + rng.normal(size=(len(truth), 5))
modality2 = rng.normal(size=(len(truth), 3))  # noise only

# random: every label in 1..n, about equal sizes, unrelated to the truth
labels = random_labels(len(truth), 10, seed=1)
assert set(labels) == {str(i) for i in range(1, 11)}
assert abs(adjusted_rand_score(truth, labels)) < 0.01
assert (labels == random_labels(len(truth), 10, seed=1)).all()  # reproducible

# true labels: passed through unchanged; missing domains get a label of their own; no ground truth -> error
obs = pd.DataFrame({"spatial_domain": pd.Categorical(["Tumor", "Immune", None, "Tumor"])})
assert list(true_labels(obs, 10)) == ["Tumor", "Immune", "unannotated", "Tumor"]
for bad_obs, n_niches in [(pd.DataFrame({"x": [1, 2]}), 10), (obs, 2)]:
  try:
    true_labels(bad_obs, n_niches)
  except ValueError as error:
    print(f"refused as expected: {error}")
  else:
    raise AssertionError("true_labels should have refused")

# neighbourhood k-means with 2 niche types recovers the checkerboard, even with a noise-only second modality
labels = neighbourhood_kmeans(coords, [modality1, modality2], 2, k=15)
ari = adjusted_rand_score(truth, labels)
assert ari > 0.9, ari
assert len(set(neighbourhood_kmeans(coords, [modality1, modality2], 10, k=15))) == 10

# pathway k-means optimises pathway_specificity: it finds two clear pathway states and beats the true labels of a
# noisier version, and any other partition we try
states = rng.integers(2, size=1000)
scores = rng.normal(size=(1000, 6)) + 3 * states[:, None] * (np.arange(6) < 2)
labels = pathway_kmeans(scores, 2)
assert adjusted_rand_score(states, labels) > 0.9
assert pathway_specificity(scores, labels) >= pathway_specificity(scores, states.astype(str)) - 1e-9
for _ in range(5):
  assert pathway_specificity(scores, labels) > pathway_specificity(scores, rng.integers(2, size=1000).astype(str))
assert len(set(pathway_kmeans(scores, 10))) == 10

print("all control-method checks passed")
