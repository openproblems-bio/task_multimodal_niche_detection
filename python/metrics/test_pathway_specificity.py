"""Toy checks of pathway_specificity: python python/metrics/test_pathway_specificity.py"""

import numpy as np
from scipy.stats import kruskal
from sklearn.metrics import roc_auc_score

from pathway_specificity import (auroc, check_n_niches, epsilon_squared, pathway_scores, pathway_specificity,
                                 rank_stats)

rng = np.random.default_rng(0)

# 4000 cells in 4 niche types of 1000; niche type t switches on the 12 genes of pathway t; 'NOISE' has no signal
truth = np.repeat(["0", "1", "2", "3"], 1000)
gene_sets = {f"P{t}": [f"g{t}_{i}" for i in range(12)] for t in range(4)}
gene_sets["NOISE"] = [f"n{i}" for i in range(12)]
gene_sets["TOO_SMALL"] = ["g0_0", "missing_1", "missing_2"]  # 1 gene measured: not used
genes = [g for name in ["P0", "P1", "P2", "P3", "NOISE"] for g in gene_sets[name]]
X = rng.normal(size=(len(truth), len(genes)))
for t in range(4):
  X[np.ix_(truth == str(t), np.arange(12 * t, 12 * t + 12))] += 3.0

S, names = pathway_scores(X, genes, gene_sets)
assert names == ["P0", "P1", "P2", "P3", "NOISE"], names

# epsilon^2 = Kruskal-Wallis H / (n - 1), also with ties; AUROC from the same rank sums equals sklearn's
S_ties = np.round(S, 1)
rank_sums, types, sizes, total = rank_stats(S_ties, truth)
for j in range(S.shape[1]):
  h = kruskal(*(S_ties[truth == t, j] for t in types)).statistic
  assert np.isclose(epsilon_squared(rank_sums, sizes, total)[j], h / (len(truth) - 1))
  for k, t in enumerate(types):
    assert np.isclose(auroc(rank_sums, sizes)[k, j], roc_auc_score(truth == t, S_ties[:, j]))

score = pathway_specificity(S, truth)
random = pathway_specificity(S, rng.permutation(truth))
merged = pathway_specificity(S, np.where(truth == "1", "0", truth))  # two programs in one niche type
halves = np.where((truth == "0") & (np.arange(len(truth)) % 2 == 0), "0b", truth)  # niche type 0 split at random
tiny = truth.copy()
tiny[rng.choice(len(truth), 5, replace=False)] = "tiny"  # 5 random cells as an extra niche type
print(f"truth {score:.3f}, random {random:.3f}, merged {merged:.3f}, "
      f"split {pathway_specificity(S, halves):.3f}, tiny {pathway_specificity(S, tiny):.3f}")
assert score > 0.4 and random < 0.01
assert merged < score - 0.1  # merging niche types with different programs is penalised
assert pathway_specificity(S, halves) < score + 0.01  # splitting at random gains nothing
assert abs(pathway_specificity(S, tiny) - score) < 0.01  # a tiny niche type barely counts

try:
  pathway_specificity(S, np.zeros(len(truth)))
except ValueError as error:
  print(f"refused as expected: {error}")
else:
  raise AssertionError("a single niche type should be refused")

# more than n_niches niche types are refused; a pathway that is the same in every cell is dropped, not NaN
for n_types in (10, 11):
  try:
    check_n_niches(rng.integers(n_types, size=500), 10)
  except ValueError as error:
    assert n_types == 11
    print(f"refused as expected: {error}")
  else:
    assert n_types == 10
# a pathway made of all gene-set genes is flat after the background correction (score 0 in every cell): dropped
_, names_flat = pathway_scores(X, genes, {**gene_sets, "ALL": genes})
assert "ALL" not in names_flat and names_flat == names
try:
  pathway_scores(X, genes[:-1] + [genes[0]], gene_sets)
except ValueError as error:
  print(f"refused as expected: {error}")
else:
  raise AssertionError("duplicate gene names should be refused")

print("all pathway_specificity checks passed")
