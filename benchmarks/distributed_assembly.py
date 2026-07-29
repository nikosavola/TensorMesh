"""Measure the threaded multi-device assembly path.

The threaded path's docstring used to imply GIL-free parallelism. This script
puts a number on it, so any future change to the phase-2 strategy (per-device
streams, a process pool, releasing the GIL in the hot loop) can be judged
against a baseline rather than argued about.

Reports, per partition count:

* total wall clock for the whole assemble call;
* the sequential baseline (one process, one submesh at a time);
* the resulting speed-up, against the ideal of ``n_parts``.

On CPU expect a speed-up close to **1.0** — assembly is Python-level dispatch
(``inspect.signature``, the ``vmap`` wrappers, the per-argument ``einsum``
construction) and holds the GIL throughout. That is the point of measuring: the
threads are for device overlap on CUDA, not for CPU throughput.

Usage
-----
    python benchmarks/distributed_assembly.py [--chara-length 0.05]
"""
import argparse
import time

import torch

import tensormesh as tm
from tensormesh import ElementAssembler
from tensormesh.distributed.assemble import _element_assemble_all
from tensormesh.distributed.mesh import DistributedMesh


class Laplace(ElementAssembler):
    def forward(self, gradu, gradv):
        return gradu @ gradv


def sequential_baseline(dmesh, quadrature_order=2):
    """Assemble every submesh one after another in the main thread."""
    t0 = time.perf_counter()
    for i in range(dmesh.num_partitions):
        sub = dmesh.submeshes[i]
        if sub is None:
            continue
        asm = Laplace.from_mesh(sub, quadrature_order=quadrature_order)
        K = asm()
        _ = K.edata.cpu(), K.row.cpu(), K.col.cpu()
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chara-length", type=float, default=0.05)
    ap.add_argument("--parts", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    torch.set_default_dtype(torch.float64)
    mesh = tm.Mesh.gen_rectangle(chara_length=args.chara_length)
    n_elem = mesh.cells["triangle"].shape[0]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"mesh: {mesh.points.shape[0]} nodes, {n_elem} elements, device={device}")
    print(f"{'parts':>6} {'threaded':>11} {'sequential':>11} {'speedup':>9} {'ideal':>7}")

    for n_parts in args.parts:
        dmesh = DistributedMesh(mesh, num_partitions=n_parts)

        # warm up python + any lazy init
        _element_assemble_all(Laplace, dmesh, 2, "reduce", {}, {})

        threaded = min(
            _timed(lambda: _element_assemble_all(Laplace, dmesh, 2, "reduce", {}, {}))
            for _ in range(args.repeats))
        sequential = min(sequential_baseline(dmesh) for _ in range(args.repeats))
        print(f"{n_parts:>6} {threaded:>10.3f}s {sequential:>10.3f}s "
              f"{sequential / threaded:>8.2f}x {n_parts:>6}x")


def _timed(fn):
    t0 = time.perf_counter()
    fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() - t0


if __name__ == "__main__":
    main()
