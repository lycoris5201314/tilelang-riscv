"""Vectorize full rows of synchronous RISC-V tile copies before MLIR emission."""

from tvm import arith, ir, tir

from .riscv_parallel import _LANES, _compact, _pure_index, _uses


def _region(expr, access):
    # Match only the canonical tl.region(BufferLoad, mask, *extents) encoding.
    if not isinstance(expr, tir.Call) or getattr(expr.op, "name", "") != "tl.tileop.region":
        return None
    if len(expr.args) < 3 or expr.annotations:
        return None
    load, mask, *sizes = expr.args
    if not isinstance(load, tir.BufferLoad) or load.predicate is not None:
        return None
    if not isinstance(mask, tir.IntImm) or int(mask) != access:
        return None
    if len(sizes) != len(load.indices) or len(sizes) != len(load.buffer.shape) or not _compact(load.buffer):
        return None
    if any(not isinstance(size, tir.IntImm) or not 0 < int(size) <= int(dim) for size, dim in zip(sizes, load.buffer.shape)):
        return None
    if any(idx.dtype != "int32" or not _pure_index(idx) for idx in load.indices):
        return None
    return load, tuple(map(int, sizes))


def _row_copy(src, dst, extents):
    # Reinsert singleton axes in their original positions on each side.
    rows = [tir.Var("copy_row", "int32") for _ in extents[:-1]]

    def indices(region, column):
        load, sizes = region
        outer = iter(rows)
        coords = [base if size == 1 else base + next(outer) for base, size in zip(load.indices[:-1], sizes[:-1])]
        return [*coords, column(load.indices[-1])]

    def copy(column):
        read = tir.BufferLoad(src[0].buffer, indices(src, column))
        return tir.BufferStore(dst[0].buffer, read, indices(dst, column))

    groups, tail = divmod(extents[-1], _LANES)
    group = tir.Var("copy_group", "int32")
    offset = group * _LANES if groups > 1 else 0
    body = copy(lambda base: tir.Ramp(base + offset, 1, _LANES))
    if groups > 1:
        body = tir.For(group, 0, groups, tir.ForKind.SERIAL, body)
    if tail:
        lane = tir.Var("copy_tail", "int32")
        rest = copy(lambda base: base + groups * _LANES + lane)
        body = tir.SeqStmt([body, tir.For(lane, 0, tail, tir.ForKind.SERIAL, rest)])
    for var, size in reversed(list(zip(rows, extents[:-1]))):
        body = tir.For(var, 0, size, tir.ForKind.SERIAL, body)
    return body


def _rewrite_copy(stmt, params, fresh, noalias, loops):
    call = stmt.value
    if not isinstance(call, tir.Call) or getattr(call.op, "name", "") != "tl.tileop.copy":
        return None
    if len(call.args) != 2 or call.annotations:
        return None
    src, dst = _region(call.args[0], 1), _region(call.args[1], 2)
    if src is None or dst is None:
        return None
    a, b = src[0].buffer, dst[0].buffer
    if a.dtype not in ("float32", "int32") or a.dtype != b.dtype or a.data.same_as(b.data):
        return None
    if any(buf not in params and buf not in fresh for buf in (a, b)):
        return None
    if a not in fresh and b not in fresh and not noalias:
        return None

    # Same-rank copies must not broadcast. Different ranks may drop unit
    # dimensions, but the vectorized logical axis must be physically last.
    x, y = src[1], dst[1]
    if min(x[-1], y[-1]) < _LANES or (len(x) == len(y) and x != y):
        return None
    extents = tuple(n for n in x if n != 1)
    if extents != tuple(n for n in y if n != 1):
        return None

    # Preserve the existing subview + memref.copy path for statically safe
    # copies. Compare against shape - size to avoid overflowing start + size.
    analyzer = arith.Analyzer()
    checks = []
    for load, sizes in (src, dst):
        for base, size, dim in zip(load.indices, sizes, load.buffer.shape):
            for test in (base >= 0, base <= int(dim) - size):
                if not analyzer.can_prove(test):
                    checks.append(test)
    if not checks:
        return None
    for loop in loops:
        if isinstance(loop, tir.For):
            analyzer.bind(loop.loop_var, ir.Range.from_min_extent(loop.min, loop.extent))
        else:
            zero = tir.const(0, loop.value.dtype)
            analyzer.bind(loop.node.var, ir.Range.from_min_extent(zero, loop.value))
    guard = analyzer.simplify(tir.all(*checks))
    if isinstance(guard, tir.IntImm):
        return _row_copy(src, dst, extents) if int(guard) else None
    # Avoid duplicating the entire fallback on a per-iteration condition in
    # the inner loops. Block-level tail checks can still select a full tile.
    if any(isinstance(loop, tir.For) and _uses(guard, loop.loop_var) for loop in loops):
        return None
    # Test both rectangles once, before forming any memory access. The
    # original copy still zero-pads input tails and discards output tails.
    return tir.IfThenElse(guard, _row_copy(src, dst, extents), stmt)


@tir.transform.prim_func_pass(opt_level=0)
def vectorize_tile_copies(func, _mod, _ctx):
    """Use RVV only when a whole tile can be read and written in bounds."""
    if not func.attrs or not func.attrs.get("tl.riscv_copy_rvv", 0):
        return func
    params = set(func.buffer_map.values())
    noalias = bool(func.attrs.get("tir.noalias", 0))
    fresh = set()
    loops = []

    def binds_range(node):
        return isinstance(node, tir.For) or (
            isinstance(node, tir.AttrStmt) and node.attr_key == "thread_extent" and isinstance(node.node, tir.IterVar)
        )

    def enter(node):
        if isinstance(node, tir.Block):
            fresh.update(node.alloc_buffers)
        elif binds_range(node):
            loops.append(node)

    def leave(node):
        if isinstance(node, tir.Evaluate):
            return _rewrite_copy(node, params, fresh, noalias, loops)
        if isinstance(node, tir.Block):
            fresh.difference_update(node.alloc_buffers)
        elif binds_range(node):
            loops.pop()
        return None

    nodes = ["tir.Block", "tir.For", "tir.AttrStmt", "tir.Evaluate"]
    return func.with_body(tir.stmt_functor.ir_transform(func.body, enter, leave, nodes))
