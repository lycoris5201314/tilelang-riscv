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
