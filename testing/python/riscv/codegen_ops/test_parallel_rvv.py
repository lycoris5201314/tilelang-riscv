"""Single-core RISC-V vector copy selection and host execution."""

import pytest
import torch

import tilelang
import tilelang.language as T
from tilelang.jit.adapter.riscv.libgen import emit_asm


def copy_kernel(width, step=1, dtype="float32", *, enabled=True, noalias=True):
    @T.prim_func
    def copy_rows(A: T.Tensor((2, width * step), dtype), B: T.Tensor((2, width), dtype)):
        with T.Kernel(1, threads=1):
            for i, j in T.Parallel(2, width):
                B[i, j] = A[i, j * step]

    func = copy_rows.with_attr("tir.noalias", noalias)
    return func.with_attr("tl.riscv_parallel_rvv", True) if enabled else func


def lower(func):
    return tilelang.lower(func, target="riscv").kernel_source


@pytest.mark.parametrize("width,dtype", [(8, "float32"), (16, "int32"), (19, "float32")])
def test_parallel_vector_copy(width, dtype):
    func = copy_kernel(width, dtype=dtype)
    ir = lower(func)
    assert "vector.transfer_read" in ir and "vector.transfer_write" in ir
    src = torch.arange(2 * width, dtype=getattr(torch, dtype)).reshape(2, width)
    run = tilelang.compile(func, target="riscv", out_idx=[1])
    torch.testing.assert_close(run(src), src, rtol=0, atol=0)


def test_parallel_copy_selection():
    for func in (
        copy_kernel(8, enabled=False),
        copy_kernel(7),
        copy_kernel(8, dtype="float16"),
        copy_kernel(8, noalias=False),
        copy_kernel(8, step=2),
    ):
        assert "vector." not in lower(func)


def test_parallel_asm():
    asm = emit_asm(lower(copy_kernel(16)), rvv256=True)
    assert "vle32.v" in asm and "vse32.v" in asm


def test_parallel_row_guard_and_padding():
    @T.prim_func
    def pad(A: T.Tensor((3, 9), "float32"), B: T.Tensor((3, 8), "float32")):
        with T.Kernel(1, threads=1):
            for i, j in T.Parallel(3, 8):
                if i > 0:
                    B[i, j] = A[i, i + j - 1]
                else:
                    B[i, j] = 0.0

    func = pad.with_attr("tir.noalias", True).with_attr("tl.riscv_parallel_rvv", True)
    assert "vector.transfer_read" in lower(func)
    src = torch.arange(27, dtype=torch.float32).reshape(3, 9)
    expected = torch.stack([torch.zeros(8), src[1, :8], src[2, 1:]])
    run = tilelang.compile(func, target="riscv", out_idx=[1])
    torch.testing.assert_close(run(src), expected, rtol=0, atol=0)


def test_broadcast_and_in_place_are_unchanged():
    @T.prim_func
    def broadcast(A: T.Tensor((8,), "float32"), B: T.Tensor((8,), "float32")):
        with T.Kernel(1, threads=1):
            for j in T.Parallel(8):
                B[j] = A[0]
            for j in T.Parallel(8):
                B[j] = B[7 - j]

    func = broadcast.with_attr("tir.noalias", True).with_attr("tl.riscv_parallel_rvv", True)
    assert "vector." not in lower(func)


@pytest.mark.parametrize("width,step,dtype", [(8, 2, "float32"), (19, 3, "int32"), (16, 2, "float32")])
def test_strided_copy(width, step, dtype):
    func = copy_kernel(width, step, dtype).with_attr("tl.riscv_parallel_strided", True)
    ir = lower(func)
    assert "vector.gather" in ir and "vector<8xi32>" in ir
    assert "vector.transfer_write" in ir
    asm = emit_asm(ir, rvv256=True)
    assert "vlse32.v" in asm and "vse32.v" in asm
    assert "e64," not in asm
    src = torch.arange(2 * width * step, dtype=getattr(torch, dtype)).reshape(2, -1)
    run = tilelang.compile(func, target="riscv", out_idx=[1])
    torch.testing.assert_close(run(src), src[:, ::step], rtol=0, atol=0)


def test_strided_copy_right_padding():
    @T.prim_func
    def pad(A: T.Tensor((2, 15), "float32"), B: T.Tensor((2, 8), "float32")):
        with T.Kernel(1, threads=1):
            for i, j in T.Parallel(2, 8):
                B[i, j] = T.if_then_else(2 * j + i < 15, A[i, 2 * j + i], 0.0)

    func = pad.with_attr("tir.noalias", True).with_attr("tl.riscv_parallel_rvv", True).with_attr("tl.riscv_parallel_strided", True)
    src = torch.arange(30, dtype=torch.float32).reshape(2, 15)
    expected = torch.stack([src[0, ::2], torch.cat([src[1, 1::2], torch.zeros(1)])])
    run = tilelang.compile(func, target="riscv", out_idx=[1])
    torch.testing.assert_close(run(src), expected, rtol=0, atol=0)


def test_strided_copy_rejects_unsupported_patterns():
    @T.prim_func
    def other(A: T.Tensor((32,), "float32"), B: T.Tensor((3, 8), "float32")):
        with T.Kernel(1, threads=1):
            for j in T.Parallel(8):
                B[0, j] = A[14 - j * 2]
            for j in T.Parallel(8):
                B[1, j] = A[(j * 2) % 11]
            for j in T.Parallel(8):
                B[2, j] = T.if_then_else(j < 3, A[j * 2], 0.0)

    func = other.with_attr("tir.noalias", True).with_attr("tl.riscv_parallel_rvv", True).with_attr("tl.riscv_parallel_strided", True)
    assert "vector." not in lower(func)
    assert "vector." not in lower(copy_kernel(8, step=2, enabled=False).with_attr("tl.riscv_parallel_strided", True))


def test_disable_vectorization_wins_over_function_attributes():
    from tvm import transform

    with transform.PassContext(config={"tir.disable_vectorize": True}):
        assert "vector." not in lower(copy_kernel(8))
        assert "vector." not in lower(copy_kernel(8, step=2).with_attr("tl.riscv_parallel_strided", True))


def test_noncompact_views_are_ineligible():
    from tvm import tir

    from tilelang.engine.riscv_parallel import _compact

    assert _compact(tir.decl_buffer((2, 8), strides=[8, 1]))
    assert not _compact(tir.decl_buffer((2, 8), strides=[9, 1]))
    assert not _compact(tir.decl_buffer((2, 8), strides=[16, 2]))
    assert not _compact(tir.decl_buffer((2, 8), elem_offset=1))
    assert not _compact(tir.decl_buffer((2, tir.Var("width", "int32"))))
