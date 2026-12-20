"""Only propagate a proven per-argument alignment to direct scalar loads."""

import numpy as np
import pytest

from harness import T, build_mlir_module, lower_tilelang_prim_to_mlir, real_mlir_source_or_skip
from tilelang import tvm


def _lower(func, guaranteed=None):
    if guaranteed is not None:
        func = func.with_attr("tl.riscv_param_alignments", {func.params[0]: guaranteed})
    return real_mlir_source_or_skip(build_mlir_module(func), "scalar_load_alignment")


def _copy(dtype="int64", layout=""):
    return tvm.script.from_source(f"""
# from tvm.script import tir as T
@T.prim_func
def copy(a: T.handle, B: T.Buffer((4,), "{dtype}"), i: T.int32):
    A = T.match_buffer(a, (4,), dtype="{dtype}"{layout})
    B[i] = A[i]
""")


@pytest.mark.parametrize("dtype,size", [("int64", 8), ("uint64", 8), ("float64", 8), ("float32", 4), ("float16", 2)])
def test_natural_alignment_only_on_load(dtype, size):
    func = _copy(dtype)
    plain = _lower(func)
    aligned = _lower(func, 64)
    assert "alignment(" not in plain
    assert aligned.count(f"alignment({size})") == 1
    assert f"alignment({size})" in next(line for line in aligned.splitlines() if "memref.load" in line)
    assert aligned.replace(f" alignment({size})", "") == plain


@pytest.mark.parametrize("guarantee", [0, -8, 1, 4, 24])
def test_invalid_or_insufficient_guarantee(guarantee):
    func = _copy()
    assert _lower(func, guarantee) == _lower(func)


def test_contiguous_does_not_imply_aligned():
    storage = np.empty(4 * 8 + 4, dtype=np.uint8)
    view = np.ndarray((4,), dtype=np.int64, buffer=storage, offset=4)
    assert view.flags.c_contiguous and view.ctypes.data % 8 == 4
    # An ordinary external argument has no ABI promise, even with TVM's
    # default data_alignment. The same applies if only 4 bytes are known.
    func = _copy()
    assert "alignment(" not in _lower(func)
    assert "alignment(" not in _lower(func, 4)


def test_conservative_tir_alignment():
    func = _copy(layout=", align=4")
    assert _lower(func, 64) == _lower(func)


def test_static_offset_in_whole_elements():
    func = _copy(layout=", elem_offset=1, offset_factor=1")
    source = _lower(func, 8)
    assert "offset: 1" in source
    assert "alignment(8)" in source


def test_dynamic_offset_stays_unannotated():
    func = tvm.script.from_source("""
# from tvm.script import tir as T
off = T.int32(is_size_var=True)
@T.prim_func
def copy(a: T.handle, B: T.Buffer((4,), "int64")):
    A = T.match_buffer(a, (4,), dtype="int64", elem_offset=off, offset_factor=1)
    B[0] = A[0]
""")
    assert "memref.load" in _lower(func)
    assert _lower(func, 64) == _lower(func)


def test_noncompact_stride_stays_unannotated():
    func = _copy(layout=", strides=(2,)")
    assert _lower(func, 64) == _lower(func)


def test_subview_does_not_inherit_alignment():
    func = tvm.script.from_source("""
# from tvm.script import tir as T
@T.prim_func
def sub(A: T.Buffer((16,), "float32"), B: T.Buffer((4,), "float32")):
    with T.block("root"):
        T.reads()
        T.writes()
        view = T.match_buffer(A[2:6], (4,), dtype="float32")
        B[0] = view[0]
""")
    plain = _lower(func)
    assert "memref.subview" in plain and "memref.load" in plain
    assert _lower(func, 64) == plain


def test_vector_element_stays_unannotated():
    func = _copy("float32x4")
    assert _lower(func, 64) == _lower(func)


def test_dynamic_shape_condition_and_parameter_identity():
    func = tvm.script.from_source("""
# from tvm.script import tir as T
@T.prim_func
def guarded(a: T.handle, b: T.handle, out: T.Buffer((1,), "int64"), i: T.int32, j: T.int32):
    n = T.int32()
    A = T.match_buffer(a, (n, 8), dtype="int64", strides=(8, 1))
    B = T.match_buffer(b, (n, 8), dtype="int64", strides=(8, 1))
    if i < n:
        out[0] = A[i, j] + B[i, j]
""")
    plain = lower_tilelang_prim_to_mlir(func, "guarded")
    declared = func.with_attr("tl.riscv_param_alignments", {func.params[1]: 64})
    source = lower_tilelang_prim_to_mlir(declared, "guarded")
    assert "scf.if" in source
    assert source.count("alignment(8)") == 1
    assert "alignment(8)" in next(line for line in source.splitlines() if "memref.load %arg1[" in line)
    assert source.replace(" alignment(8)", "") == plain


def test_ramp_keeps_vector_lowering():
    func = tvm.script.from_source("""
# from tvm.script import tir as T
@T.prim_func
def ramp(A: T.Buffer((16,), "float32"), B: T.Buffer((16,), "float32")):
    for i in T.serial(4):
        idx = T.Ramp(i * 4, 1, 4)
        B[idx] = A[idx]
""")
    plain = _lower(func)
    assert "vector.transfer_read" in plain
    assert _lower(func, 64) == plain


def test_packed_view_load_is_unchanged():
    @T.prim_func
    def unpack(A: T.Tensor((4,), T.float32), B: T.Tensor((4,), T.float32)):
        with T.Kernel(1, threads=1):
            packed = T.alloc_local((2,), T.float32x2)
            view = T.view(packed, (4,), T.float32)
            for i in T.serial(4):
                view[i] = A[i]
            for i in T.serial(4):
                B[i] = view[i]

    plain = lower_tilelang_prim_to_mlir(unpack, "unpack")
    declared = unpack.with_attr("tl.riscv_param_alignments", {unpack.params[0]: 64})
    assert "vector.extract" in plain
    source = lower_tilelang_prim_to_mlir(declared, "unpack")
    assert source.count("alignment(4)") == 1
    assert "alignment(4)" in next(line for line in source.splitlines() if "memref.load %arg0[" in line)
    assert source.replace(" alignment(4)", "") == plain
