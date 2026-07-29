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

## Error-handling convention

`assert` is for **internal invariants**, never for validating caller input.
`python -O` strips every `assert`, so a stripped shape check turns bad input into
a silently wrong result instead of an error. Anything checking a caller-supplied
argument raises:

| Situation | Exception |
|---|---|
| wrong type or dtype | `TypeError` |
| wrong shape or value | `ValueError` |
| wrong state (stale cache, uninitialised operator) | `RuntimeError` |

Never `raise Exception(...)` — it forces callers to catch the base class.
Post-conditions and cannot-happen branches are exactly what `assert` is for.

`tests/test_input_validation.py` pins these types and must pass under both
`pytest` and `python -O -m pytest`.

[full]: https://docs.tensor-mesh.com/community/contributing.html
