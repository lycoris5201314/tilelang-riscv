"""RISC-V lowering of barrier-separated fills in a serialized thread block."""

import re

import pytest

from harness import T, lower_tilelang_prim_to_mlir


def _shared_store_extents(mlir):
    """Report non-unit loop bounds surrounding each explicit shared store."""
    constants = {}
    loops = []
    stores = []
    for line in mlir.splitlines():
        indent = len(line) - len(line.lstrip())
        while loops and loops[-1][0] >= indent:
            loops.pop()
        if m := re.match(r"\s*(%\w+) = arith.constant (\d+) :", line):
            constants[m[1]] = int(m[2])
        elif m := re.match(r"\s*(%\w+) = arith.index_cast (%\w+) :", line):
            constants[m[1]] = constants.get(m[2])
        elif m := re.match(r"\s*scf.for .*? to (%\w+) step", line):
            loops.append((indent, constants.get(m[1])))
        elif re.search(r"memref.store .*?, %alloca\w*\[", line):
            stores.append([bound for _, bound in loops if bound != 1])
    return stores


@pytest.mark.parametrize("value", [0, 7])
def test_uniform_partial_fill_after_shared_write(value):
    @T.prim_func
    def kernel(out: T.Tensor((8,), "int32")):
        with T.Kernel(1, threads=8):
            tid = T.get_thread_binding()
            buf = T.alloc_shared((8,), "int32")
            buf[tid] = tid + 1
            T.sync_threads()
            T.fill(buf[2:6], value)
            T.sync_threads()
            out[tid] = buf[tid]

    mlir = lower_tilelang_prim_to_mlir(kernel, "uniform_partial_fill")
    assert _shared_store_extents(mlir) == [[8], [4]], mlir


def test_uniform_full_reset_after_write():
    @T.prim_func
    def kernel(out: T.Tensor((8,), "int32")):
        with T.Kernel(1, threads=8):
            tid = T.get_thread_binding()
            buf = T.alloc_shared((8,), "int32")
            buf[tid] = tid + 1
            T.sync_threads()
            T.clear(buf)
            T.sync_threads()
            out[tid] = buf[tid]

    mlir = lower_tilelang_prim_to_mlir(kernel, "uniform_reset")
    assert _shared_store_extents(mlir) == [[8], [8]], mlir


def test_per_lane_slice_keeps_all_threads():
    @T.prim_func
    def kernel(out: T.Tensor((8,), "int32")):
        with T.Kernel(1, threads=8):
            tid = T.get_thread_binding()
            buf = T.alloc_shared((8,), "int32")
            T.fill(buf[tid : tid + 1], 7)
            T.sync_threads()
            out[tid] = buf[tid]

    mlir = lower_tilelang_prim_to_mlir(kernel, "lane_slice")
    assert _shared_store_extents(mlir) == [[8]], mlir


def test_guarded_fill_keeps_predicate():
    @T.prim_func
    def kernel(out: T.Tensor((8,), "int32")):
        with T.Kernel(1, threads=8):
            tid = T.get_thread_binding()
            buf = T.alloc_shared((8,), "int32")
            if tid == 3:
                T.clear(buf)
            T.sync_threads()
            out[tid] = buf[tid]

    mlir = lower_tilelang_prim_to_mlir(kernel, "guarded_fill")
    assert "scf.if" in mlir
    assert _shared_store_extents(mlir) == [[8, 8]], mlir


@pytest.mark.parametrize(
    "dtype, value, partial, expected",
    [
        ("int32", 0, False, []),
        ("int32", 0, True, [[4]]),
        ("int32", 3, False, [[8]]),
        ("float32", 0, False, [[8]]),
    ],
)
def test_only_fresh_full_integer_clear_is_redundant(dtype, value, partial, expected):
    @T.prim_func
    def kernel(out: T.Tensor((8,), dtype)):
        with T.Kernel(1, threads=8):
            tid = T.get_thread_binding()
            buf = T.alloc_shared((8,), dtype)
            if partial:
                T.fill(buf[2:6], value)
            else:
                T.fill(buf, value)
            T.sync_threads()
            out[tid] = buf[tid]

    mlir = lower_tilelang_prim_to_mlir(kernel, "initial_shared_fill")
    assert mlir.count("linalg.fill") == 1
    assert _shared_store_extents(mlir) == expected, mlir


def test_fresh_clear_does_not_remove_later_reset():
    @T.prim_func
    def kernel(out: T.Tensor((2, 8), "int32")):
        with T.Kernel(1, threads=8):
            tid = T.get_thread_binding()
            buf = T.alloc_shared((8,), "int32")
            T.clear(buf)
            T.sync_threads()
            buf[tid] = buf[tid] + tid + 1
            T.sync_threads()
            out[0, tid] = buf[tid]
            T.sync_threads()
            T.clear(buf)
            T.sync_threads()
            out[1, tid] = buf[tid]

    mlir = lower_tilelang_prim_to_mlir(kernel, "later_reset")
    assert mlir.count("linalg.fill") == 1
    assert _shared_store_extents(mlir) == [[8], [8]], mlir
