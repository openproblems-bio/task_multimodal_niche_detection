"""Toy tests of homogeneity.py, where the answer is known.

Run from the root of the repository: python python/metrics/test_homogeneity.py

Ten cells, 6 in domain B and 4 in domain T:
- niches that split B into two clean pieces score 1 (splitting a domain is not an error);
- niches that mix the domains ({B,B,B,T}, {B,B,B,T}, {T,T}) score 1 - 0.649 / 0.971 = 0.332;
- a single niche type for all cells says nothing about the domains: 0.
The true domains themselves (2 types here) score 1, and fewer niche types than allowed are accepted.
Unannotated cells are left out, and the script refuses missing ground truth and more niche types than allowed.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parent))
from homogeneity import check_n_niches, homogeneity  # noqa: E402

truth = np.array(list("BBBBBBTTTT"), dtype=object)
clean_split = ["1", "1", "1", "2", "2", "2", "3", "3", "3", "3"]
mixed = ["1", "1", "1", "2", "2", "2", "1", "2", "3", "3"]  # 1: B B B T; 2: B B B T; 3: T T

h_clean, h_mixed, h_one = homogeneity(truth, clean_split), homogeneity(truth, mixed), homogeneity(truth, ["0"] * 10)
print(f"clean split {h_clean:.3f}   mixed {h_mixed:.3f}   one niche type {h_one:.3f}")
assert np.isclose(h_clean, 1)
expected = 1 - (0.4 * 0.8113 + 0.4 * 0.8113) / 0.9710  # H(B 3/4, T 1/4) = 0.8113 bits; H(6/10, 4/10) = 0.9710 bits
assert np.isclose(h_mixed, expected, atol=1e-3), (h_mixed, expected)
assert np.isclose(h_one, 0)

# unannotated cells (missing, 'unannotated', 'unspecified') are left out, whatever their niche
truth_gaps = np.append(truth, [None, "unannotated", "unspecified"])
assert np.isclose(homogeneity(truth_gaps, mixed + ["1", "2", "3"]), h_mixed)


def fails(f, *args):
  try:
    f(*args)
  except ValueError as e:
    print(f"  refused as expected: {e}")
    return True
  return False


assert fails(homogeneity, np.array(["unannotated"] * 10, dtype=object), clean_split)  # no ground truth
assert fails(homogeneity, np.array(["B"] * 10, dtype=object), clean_split)  # one domain only
# fewer niche types than allowed are accepted: the true domains score exactly 1
check_n_niches(truth, 10)
assert np.isclose(homogeneity(truth, truth), 1)
# an empty niche type changes nothing: the same labels score the same whether 10 or only 3 types are allowed
check_n_niches(clean_split, 3)
check_n_niches(clean_split, 10)
check_n_niches([str(i) for i in range(10)], 10)
assert fails(check_n_niches, [str(i) for i in range(11)], 10)  # 11 niche types, at most 10 allowed
print("All toy checks passed")
