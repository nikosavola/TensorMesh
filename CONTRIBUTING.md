# Contributing to TensorMesh

Thanks for your interest in contributing!

The full contributor guide — dev environment setup, running the test
suite, building the docs, code style, and the PR review process —
lives in the rendered documentation:

**→ [docs.tensor-mesh.com/community/contributing](https://docs.tensor-mesh.com/community/contributing.html)**

A 30-second summary if you're in a hurry:

1. **Got a question?** → ask on
   [Discussions Q&A](https://github.com/camlab-ethz/TensorMesh/discussions/categories/q-a)
   or [Discord](https://discord.gg/EC9kbHSnrx).
2. **Found a bug?** → file a
   [bug report](https://github.com/camlab-ethz/TensorMesh/issues/new/choose).
3. **Have an idea?** → float it on
   [Discussions → Ideas & RFCs](https://github.com/camlab-ethz/TensorMesh/discussions/categories/ideas-rfcs)
   before writing the PR for larger features.
4. **Sending a patch?** → see the [full contributing guide][full] for
   setup, tests, docs build, and PR conventions.
5. **Sign off your commits.** TensorMesh uses the [Developer Certificate
   of Origin](DCO); every commit must end with
   `Signed-off-by: Your Name <your@email>`. Just pass `-s` to `git
   commit` and Git adds the line for you.

## Local checks

The CI gates below run on every PR; run them locally first:

```bash
pytest tests/ -q                 # suite; DeprecationWarning/FutureWarning are errors
ruff check tensormesh tests      # blocking lint (narrow, correctness-focused set)
mypy tensormesh                  # informational for now
python -O -m pytest tests/ -q    # informational: see the note in ci.yml
```

Two conventions the tooling enforces or assumes:

- **Warnings are errors.** `DeprecationWarning` and `FutureWarning` fail the
  suite, so an announced PyTorch behaviour change (a `torch.cross` without
  `dim=`, a `torch.meshgrid` without `indexing=`) is caught at the PR rather
  than after the default flips. If you are deliberately testing a deprecated
  API, assert the warning with `pytest.warns(...)`.
- **`assert` is for internal invariants, not input validation.** Anything that
  checks a caller-supplied argument should raise `TypeError` (wrong type or
  dtype), `ValueError` (wrong shape or value) or `RuntimeError` (wrong state),
  because `python -O` strips `assert` and a stripped shape check turns bad input
  into a silently wrong result rather than an error. Post-conditions and
  cannot-happen branches are exactly what `assert` is for.

[full]: https://docs.tensor-mesh.com/community/contributing.html
