# `mesh_to_pyvista` writes scratch files into the current working directory and consumes the global NumPy RNG

**Labels:** `bug`, `safety`, `visualization`

## Summary

`mesh_to_pyvista` round-trips the mesh through a `.vtu` file written into
**`os.getcwd()`**, named from the PID plus a draw from the **global** NumPy RNG.
Three distinct problems: it pollutes (or fails in) the user's working directory,
it silently perturbs the reproducibility of any script that seeds NumPy, and the
name has only 10 000 possible values.

For a library used inside ML training loops, the RNG side effect is the serious
one: calling a plotting helper changes the random stream, so a "seeded" run is no
longer reproducible, and *whether* it changes depends on how many times you
plotted.

## Root cause

`tensormesh/visualization/utils.py:204-215`:

```python
tmp_filename = f".tmp_mesh_{os.getpid()}_{np.random.randint(0, 10000)}.vtu"

try:
    m_io.write(tmp_filename)
    pv_mesh = pv.read(tmp_filename)
except Exception as e:
    if os.path.exists(tmp_filename):
        os.remove(tmp_filename)
    raise e

if os.path.exists(tmp_filename):
    os.remove(tmp_filename)
```

* `np.random.randint` advances the **global** `numpy.random` state.
* Relative path → CWD. Read-only CWD (containers, HPC job dirs, installed-package
  dirs) fails outright; otherwise the file is left behind if the process is killed
  between `write` and `remove`, and `.tmp_mesh_*.vtu` is not in `.gitignore`.
* PID + 10 000 values is not collision-safe for concurrent plotting (two threads,
  or two ranks sharing a filesystem with the same PID namespace).
* The `try/except/raise e` pattern rebinds the traceback; bare `raise` preserves it.

## Proposed fix

```python
import tempfile, os

with tempfile.TemporaryDirectory(prefix="tensormesh-pv-") as tmpdir:
    path = os.path.join(tmpdir, "mesh.vtu")
    m_io.write(path)
    pv_mesh = pv.read(path)
    pv_mesh = pv_mesh.copy()      # detach from the file before the dir is removed
return pv_mesh
```

This removes the RNG use, honours `TMPDIR`, and cleans up on any exit path
including exceptions. Verify that `pv.read` fully materialises the data (PyVista
readers can be lazy) — hence the explicit `.copy()` before the directory is
reclaimed.

Two neighbours in the same module worth the same pass:

* `setup_headless` (`visualization/utils.py:99-105`) wraps `pv.start_xvfb()` in
  `except Exception: pass`, so a headless-rendering failure surfaces later as an
  unrelated render error. Warn with the captured exception.
* While auditing global-RNG use: `mesh/partition.py:165` calls `torch.rand` on the
  fallback path (covered in the silent-fallbacks issue) — same class of problem in
  the numerics rather than the plotting.

If a file round-trip is avoidable altogether, constructing the
`pyvista.UnstructuredGrid` directly from the connectivity + celltype arrays would
be both faster and side-effect-free; that is a larger change and can be a
follow-up.

## Acceptance criteria

* No file is created in the CWD by any visualization call; a test asserts the CWD
  listing is unchanged before/after.
* `np.random.get_state()` is unchanged across a `mesh_to_pyvista` call.
* The helper works with a read-only CWD.
* No scratch file survives an exception raised during `write` / `read`.
