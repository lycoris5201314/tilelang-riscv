"""Block-local row order for barrier-separated integer histograms."""

import pytest
import torch

import tilelang
from harness import T, lower_tilelang_prim_to_mlir


def _histogram(blocks=3, threads=8, width=3, variant="count"):
    n = T.dynamic("n")
    dtype = "float32" if variant == "float" else "int32"
    step = blocks * threads + int(variant == "wrong_step")

    @T.prim_func
    def histogram(data: T.Tensor((n, width), "int32"), out: T.Tensor((blocks, threads), dtype)):
        with T.Kernel(blocks, threads=threads) as bx:
            tx = T.get_thread_binding()
            hist = T.alloc_shared((threads,), dtype)
            T.clear(hist)
            T.sync_threads()
            for i in T.serial(bx * threads + tx, n, step):
                for j in T.serial(width):
                    key = data[i, j]
                    if key >= 0:
                        if variant == "float":
                            T.atomic_add(hist[key], 1.0)
                        elif variant == "shared_read":
                            T.atomic_add(hist[key], hist[0])
                        elif variant == "lane":
                            T.atomic_add(hist[tx], 1)
                        elif variant == "extra_store":
                            T.atomic_add(hist[key], 1)
                            out[bx, tx] = key
                        else:
                            T.atomic_add(hist[key], 1)
            T.sync_threads()
            out[bx, tx] = hist[tx]

    return histogram


def _enabled(func):
    return func.with_attr("tl.riscv_block_contiguous_count", True)


def test_block_contiguous_count_is_opt_in():
    func = _histogram()
    plain = lower_tilelang_prim_to_mlir(func, "histogram")
    disabled = func.with_attr("tl.riscv_block_contiguous_count", False)
    assert plain == lower_tilelang_prim_to_mlir(disabled, "histogram")
    assert "arith.minsi" not in plain and "arith.floordivsi" in plain


@pytest.mark.parametrize("blocks,threads,width", [(3, 8, 3), (2, 16, 5)])
def test_block_contiguous_count(blocks, threads, width):
    mlir = lower_tilelang_prim_to_mlir(_enabled(_histogram(blocks, threads, width)), "block_contiguous_count")
    assert mlir.count("arith.minsi") == 1
    assert "arith.floordivsi" not in mlir
    assert f"arith.constant {blocks * threads} : index" in mlir
    assert mlir.index("arith.minsi") < mlir.index("memref.load %arg0")


@pytest.mark.parametrize("variant", ["float", "shared_read", "extra_store", "wrong_step", "lane"])
def test_preserve_order_when_count_pattern_is_not_proven(variant):
    mlir = lower_tilelang_prim_to_mlir(_enabled(_histogram(variant=variant)), "keep_order_" + variant)
    plain = lower_tilelang_prim_to_mlir(_histogram(variant=variant), "keep_order_" + variant)
    assert mlir == plain
    assert "arith.minsi" not in mlir
    assert "arith.floordivsi" in mlir


def test_count_per_block_with_partial_and_empty_tiles():
    # Check per-block results so a global redistribution cannot pass by accident.
    blocks, threads, width = 2, 128, 3
    kernel = tilelang.compile(_enabled(_histogram(blocks, threads, width)), out_idx=[], target="riscv")
    try:
        for n in (1, 127, 128, 129, 255, 256, 257, 513):
            data = torch.arange(n * width, dtype=torch.int32).reshape(n, width) % 13 - 1
            data[::5] = -1
            data[1::7] = 2
            actual = torch.full((blocks, threads), -1, dtype=torch.int32)
            kernel(data, actual)
            owner = torch.arange(n) // threads % blocks
            for b in range(blocks):
                keys = data[owner == b]
                expected = torch.bincount(keys[keys >= 0].long(), minlength=threads)
                torch.testing.assert_close(actual[b], expected.int())
    finally:
        kernel.close()
