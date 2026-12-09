"""Toy check of the spatial_blobs baseline: python python/methods/test_spatial_blobs.py"""

import numpy as np
import pandas as pd

from spatial_blobs import spatial_blobs

# a 60 x 60 grid: 10 labels, each a compact patch (much smaller spread than the whole grid)
x, y = np.meshgrid(np.arange(60), np.arange(60))
coords = np.c_[x.ravel(), y.ravel()].astype(float)
labels = spatial_blobs(coords, 10)
assert set(labels) == {str(i) for i in range(1, 11)}
spread = pd.DataFrame(coords).groupby(labels).std().mean().mean()
assert spread < 0.5 * coords.std(axis=0).mean(), spread
assert (labels == spatial_blobs(coords, 10)).all()  # reproducible

print("spatial_blobs checks passed")
