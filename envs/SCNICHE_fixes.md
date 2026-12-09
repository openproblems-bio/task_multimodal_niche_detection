# scNiche local fixes

Patches applied to scNiche 1.1.1 in the `scniche312` env. Same convention as
`SEDR_fixes.md` in Day2-multimodal-niches. A reinstall from GitHub drops them -- re-apply.

Installed copy:
`/opt/miniconda3/envs/scniche312/lib/python3.12/site-packages/scniche/`
(a `.bak` of the original file sits next to it)

---

## 1. `np.hstack` called with a generator (2026-12-08)

**File:** `scniche/trainer/_train.py`, lines 50 and 229 (`Runner.__init__` and the batch path)

**Symptom:**
```
TypeError: arrays to stack must be passed as a "sequence" type such as list or tuple.
```
raised from `sn.tr.Runner(adata, ...)`.

**Cause:** upstream writes
```python
self.mik = np.hstack((g.ndata['mik'] for g in self.graph))
```
The inner parentheses make a **generator**, not a tuple. NumPy deprecated this in 1.16 and
**removed it in 1.24**. The authors' environment pins numpy 1.22.4, where it still worked
with only a DeprecationWarning, so the bug never surfaced upstream. This env runs numpy
1.26.4 (forced by scanpy/anndata), so it is fatal.

**Fix:** use a list comprehension, in both places:
```python
self.mik = np.hstack([g.ndata['mik'] for g in self.graph])   # line 50
mik      = np.hstack([g.ndata['mik'] for g in graphs])       # line 229
```

**Not reported upstream.** scNiche's last release is v1.1.1 (Aug 2025) and the repo has
had no commits since; consider opening an issue at github.com/ZJUFanLab/scNiche.

---

## Known but not patched

- `dask.dataframe` legacy-implementation FutureWarning, and a `pkg_resources is deprecated`
  UserWarning from `xarray_schema` (pulled in by spatialdata 0.4.0). Both harmless;
  the latter is why setuptools is held at <81.
