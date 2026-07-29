"""Shared test configuration.

Centralises what was previously repeated (or missing) per file:

* **A seeded RNG per test.** Several tests draw random meshes / matrices; an
  unseeded global generator makes a failure hard to reproduce and lets one test
  perturb the next through the shared default generator.
* **The ``cuda`` marker**, so ``--strict-markers`` accepts
  ``@pytest.mark.cuda`` and CUDA-only tests report as skipped on a CPU runner
  instead of each file hand-rolling its own ``skipif``.
* **An opt-in ``float64`` fixture** for tests that want the library's stated
  working precision without repeating the boilerplate.

.. note::

   Making float64 the *default* for the whole suite would be the natural reading
   of the project's "CPU + float64 by convention" note, but 11 existing tests
   construct float32 tensors explicitly and fail against a float64 default. The
   fixture below is therefore opt-in; converting those tests is a separate piece
   of work from wiring up the tooling.
"""
import pytest
import torch


@pytest.fixture(autouse=True)
def _seeded_rng():
    """Give every test a known RNG state."""
    torch.manual_seed(0)


@pytest.fixture
def float64():
    """Run this test with ``torch.float64`` as the default dtype."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield torch.float64
    finally:
        torch.set_default_dtype(previous)


def pytest_collection_modifyitems(config, items):
    """Skip anything marked ``cuda`` when no device is available."""
    if torch.cuda.is_available():
        return
    skip_cuda = pytest.mark.skip(reason="no CUDA device available")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip_cuda)
