"""RISC-V T.copy selection, bounds and scalar fallback semantics."""

import pytest
import torch

import tilelang
import tilelang.language as T
from tilelang.jit.adapter.riscv.libgen import emit_asm


def tiled_copy(width, dtype="float32", rows=4, output_rows=4, shift=0):
    @T.prim_func
    def kernel(A: T.Tensor((rows, width), dtype), B: T.Tensor((1, output_rows, width), dtype)):
        with T.Kernel(2, threads=1) as bx:
            tile = T.alloc_shared((2, width), dtype)
            T.copy(A[bx * 2 + shift, 0], tile)
            T.copy(tile, B[0, bx * 2, 0])

    return kernel


def enabled(func):
    return func.with_attr("tl.riscv_copy_rvv", True)


def lower(func):
    return tilelang.lower(func, target="riscv").kernel_source


@pytest.mark.parametrize("width,dtype", [(8, "float32"), (16, "int32"), (19, "float32")])
def test_copy_full_tiles_and_rank_change(width, dtype):
    func = enabled(tiled_copy(width, dtype))
    ir = lower(func)
    assert ir.count("vector.transfer_read") == ir.count("vector.transfer_write") == 2
    assert "scf.if" not in ir
    if width == 19:
        assert "memref.load" in ir
    src = torch.arange(4 * width, dtype=getattr(torch, dtype)).reshape(4, width)
    actual = tilelang.compile(func, target="riscv", out_idx=[1])(src)
    torch.testing.assert_close(actual, src.unsqueeze(0), rtol=0, atol=0)


@pytest.mark.parametrize("rows,output_rows,shift", [(3, 4, 0), (4, 3, 0), (4, 4, -1), (3, 3, 0)])
def test_copy_input_padding_and_output_clipping(rows, output_rows, shift):
    func = enabled(tiled_copy(11, rows=rows, output_rows=output_rows, shift=shift))
    ir = lower(func)
    assert "vector.transfer_read" in ir and "scf.if" in ir
    src = torch.arange(1, 1 + rows * 11, dtype=torch.float32).reshape(rows, 11)
    expected = torch.zeros((1, output_rows, 11))
    for row in range(output_rows):
        if 0 <= row + shift < rows:
            expected[0, row] = src[row + shift]
    actual = tilelang.compile(func, target="riscv", out_idx=[1])(src)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_copy_selective_enablement():
    assert "vector." not in lower(tiled_copy(8))
    assert "vector." not in lower(enabled(tiled_copy(7)))
    assert "vector." not in lower(enabled(tiled_copy(8, dtype="float16")))
    assert "vector." not in lower(tiled_copy(8).with_attr("tl.riscv_parallel_rvv", True))
    with tilelang.tvm.transform.PassContext(config={"tir.disable_vectorize": True}):
        assert "vector." not in lower(enabled(tiled_copy(8)))


def test_keep_static_memref_copy():
    @T.prim_func
    def kernel(A: T.Tensor((2, 8), "float32"), B: T.Tensor((2, 8), "float32")):
        with T.Kernel(1, threads=1):
            T.copy(A, B)

    func = kernel.with_attr("tir.noalias", True)
    assert "memref.copy" in lower(func)
    assert lower(func) == lower(enabled(func))


def test_copy_parameter_alias_contract():
    @T.prim_func
    def kernel(A: T.Tensor((4, 8), "float32"), B: T.Tensor((4, 8), "float32")):
        with T.Kernel(2, threads=1) as bx:
            T.copy(A[bx * 2:bx * 2 + 2, :], B[bx * 2:bx * 2 + 2, :])

    func = enabled(kernel)
    assert "vector." not in lower(func.with_attr("tir.noalias", False))
    ir = lower(func.with_attr("tir.noalias", True))
    assert "vector.transfer_read" in ir
    asm = emit_asm(ir, rvv256=True)
    assert "vle32.v" in asm and "vse32.v" in asm and "e64," not in asm


def test_copy_rejects_overlapping_and_broadcast_regions():
    @T.prim_func
    def kernel(A: T.Tensor((4, 8), "float32"), B: T.Tensor((4, 8), "float32")):
        with T.Kernel(2, threads=1) as bx:
            T.copy(A[bx:bx + 1, :], B[bx * 2:bx * 2 + 2, :])
            T.copy(B[bx:bx + 2, :], B[bx + 1:bx + 3, :])

    func = kernel.with_attr("tir.noalias", True)
    assert lower(func) == lower(enabled(func))


def test_copy_inner_dimension_padding_and_clipping():
    @T.prim_func
    def kernel(A: T.Tensor((2, 13), "int32"), B: T.Tensor((2, 15), "int32")):
        with T.Kernel(2, threads=1) as bx:
            tile = T.alloc_shared((2, 8), "int32")
            T.copy(A[0, bx * 8], tile)
            T.copy(tile, B[0, bx * 8])

    func = enabled(kernel)
    ir = lower(func)
    assert ir.count("vector.transfer_read") == 2 and "scf.if" in ir
    # Give the output extra storage so any write into the clipped column is visible.
    src = torch.arange(1, 27, dtype=torch.int32).reshape(2, 13)
    dst = torch.full((33,), -9, dtype=torch.int32)
    run = tilelang.compile(func, target="riscv")
    run(src, dst[:30].view(2, 15))
    expected = torch.nn.functional.pad(src, (0, 2))
    torch.testing.assert_close(dst[:30].view(2, 15), expected, rtol=0, atol=0)
    assert dst[30:].tolist() == [-9, -9, -9]


def test_copy_loop_range_proof():
    @T.prim_func
    def kernel(A: T.Tensor((8, 24), "float32"), B: T.Tensor((8, 24), "float32")):
        with T.Kernel(2, threads=1) as bx:
            tile = T.alloc_shared((4, 8), "float32")
            for k in T.serial(3):
                T.copy(A[bx * 4, k * 8], tile)
                T.copy(tile, B[bx * 4, k * 8])

    func = enabled(kernel)
    ir = lower(func)
    assert "scf.if" not in ir and ir.count("vector.transfer_write") == 2
    src = torch.arange(8 * 24, dtype=torch.float32).reshape(8, 24)
    actual = tilelang.compile(func, target="riscv", out_idx=[1])(src)
    torch.testing.assert_close(actual, src, rtol=0, atol=0)


def test_copy_type_conversion_and_hints_stay_on_original_path():
    @T.prim_func
    def kernel(A: T.Tensor((4, 8), "float32"), B: T.Tensor((4, 8), "int32")):
        with T.Kernel(2, threads=1) as bx:
            tile = T.alloc_shared((2, 8), "float32")
            T.copy(A[bx * 2, 0], tile, coalesced_width=2)
            T.copy(tile, B[bx * 2, 0])

    assert lower(kernel) == lower(enabled(kernel))


def test_loop_dependent_tail_avoids_duplicating_inner_copy():
    @T.prim_func
    def kernel(A: T.Tensor((3, 8), "float32"), B: T.Tensor((4, 8), "float32")):
        with T.Kernel(1, threads=1):
            tile = T.alloc_shared((2, 8), "float32")
            for k in T.serial(2):
                T.copy(A[k * 2, 0], tile)
                T.copy(tile, B[k * 2, 0])

    func = enabled(kernel)
    # Input needs a loop-dependent tail check. Output is provably in bounds.
    ir = lower(func)
    assert ir.count("vector.transfer_read") == 1 and "scf.if" in ir
    src = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    actual = tilelang.compile(func, target="riscv", out_idx=[1])(src)
    torch.testing.assert_close(actual, torch.nn.functional.pad(src, (0, 0, 0, 1)), rtol=0, atol=0)
