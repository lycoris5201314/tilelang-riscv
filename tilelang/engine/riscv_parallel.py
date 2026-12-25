"""Opt-in vectorization of independent, full-width RISC-V row copies."""

from tvm import arith, tir

_ATTR = "tl.riscv_parallel_rvv"
_LANES = 8  # 256-bit target, LMUL=1 and 32-bit elements


def _uses(expr, var):
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, tir.Var) and node.same_as(var):
            found = True

    tir.stmt_functor.post_order_visit(expr, visit)
    return found


def _pure_index(expr):
    # Row guards and address calculations can be shared only if moving them
    # does not change memory accesses, traps or observable calls.
    ok = True

    def visit(node):
        nonlocal ok
        if isinstance(node, (tir.Div, tir.Mod, tir.FloorDiv, tir.FloorMod)):
            if not isinstance(node.b, tir.IntImm) or int(node.b) <= 0:
                ok = False
        if isinstance(node, (tir.BufferLoad, tir.ProducerLoad)):
            ok = False
        if isinstance(node, tir.Call) and getattr(node.op, "name", "") != "tir.bitwise_and":
            ok = False

    tir.stmt_functor.post_order_visit(expr, visit)
    return ok


def _always_true(expr):
    if isinstance(expr, tir.IntImm):
        return bool(int(expr))
    if isinstance(expr, tir.Call) and getattr(expr.op, "name", "") == "tir.bitwise_and":
        return all(_always_true(arg) for arg in expr.args)
    return False


def _compact(buffer):
    stride = 1
    for dim in reversed(range(len(buffer.shape))):
        size = buffer.shape[dim]
        if not isinstance(size, tir.IntImm) or int(size) <= 0:
            return False
        if len(buffer.strides):
            actual = buffer.strides[dim]
            if not isinstance(actual, tir.IntImm) or int(actual) != stride:
                return False
        stride *= int(size)
    return 0 < stride < 2**31 and isinstance(buffer.elem_offset, tir.IntImm) and int(buffer.elem_offset) == 0


def _rewrite(loop, fresh, params, noalias, analyzer):
    if not isinstance(loop, tir.For) or loop.kind != tir.ForKind.PARALLEL or len(loop.annotations):
        return None
    j = loop.loop_var
    if j.dtype != "int32" or not isinstance(loop.min, tir.IntImm) or int(loop.min) != 0:
        return None
    if not isinstance(loop.extent, tir.IntImm) or not _LANES <= int(loop.extent) < 2**31:
        return None
    width = int(loop.extent)
    groups, tail = divmod(width, _LANES)
    body = loop.body
    condition = None
    if isinstance(body, tir.IfThenElse):
        condition = body.condition
        if _uses(condition, j) or not _pure_index(condition):
            return None
        body = body.then_case
    if not isinstance(body, tir.BufferStore) or body.predicate is not None:
        return None
    value = body.value
    if isinstance(value, tir.Call) and getattr(value.op, "name", "") == "tir.if_then_else":
        guard, value, _ = value.args
        guard = analyzer.simplify(guard)
        if not _always_true(guard):
            return None
    if not isinstance(value, tir.BufferLoad) or value.predicate is not None:
        return None

    src, dst = value.buffer, body.buffer
    if src.dtype not in ("float32", "int32") or src.dtype != dst.dtype or src.data.same_as(dst.data):
        return None
    if not (_compact(src) and _compact(dst)):
        return None
    # Only block-owned allocations and actual parameter buffers are eligible.
    # Two function arguments can alias unless the ABI explicitly excludes it.
    if any(buf not in fresh and buf not in params for buf in (src, dst)):
        return None
    if src not in fresh and dst not in fresh and not noalias:
        return None
    if not len(value.indices) or not len(body.indices) or not body.indices[-1].same_as(j) or width > int(dst.shape[-1]):
        return None
    for access in (body, value):
        if any(not _pure_index(idx) for idx in access.indices):
            return None
        if any(_uses(idx, j) for idx in access.indices[:-1]):
            return None
    index = value.indices[-1]
    if index.dtype != "int32":
        return None
    base = analyzer.simplify(tir.stmt_functor.substitute(index, {j: tir.const(0, "int32")}))
    if not analyzer.can_prove_equal(index, base + j):
        return None

    # Keep a scalar fallback for any row we cannot certify. Do not compute
    # base + width in a guard: that addition could itself overflow.
    last_base = int(src.shape[-1]) - groups * _LANES
    if last_base < 0:
        return None
    valid = analyzer.simplify(tir.all(base >= 0, base <= last_base))
    if isinstance(valid, tir.IntImm) and not int(valid):
        return None
    if condition is not None:
        valid = analyzer.simplify(tir.all(condition, valid))

    group = tir.Var("rvv_group", "int32")
    start = group * _LANES
    read = tir.BufferLoad(src, [*value.indices[:-1], tir.Ramp(base + start, 1, _LANES)])
    store = tir.BufferStore(dst, read, [*body.indices[:-1], tir.Ramp(start, 1, _LANES)])
    result = tir.For(group, 0, groups, tir.ForKind.SERIAL, store)
    if tail:
        lane = tir.Var("rvv_tail", "int32")
        rest = tir.stmt_functor.substitute(body, {j: lane + groups * _LANES})
        result = tir.SeqStmt([result, tir.For(lane, 0, tail, tir.ForKind.SERIAL, rest)])
    if isinstance(valid, tir.IntImm):
        return result if int(valid) else None
    return tir.IfThenElse(valid, result, loop)


@tir.transform.prim_func_pass(opt_level=0)
def vectorize_parallel_copies(func, _mod, _ctx):
    """Use proven in-bounds last-axis Ramp accesses, leaving all other loops intact."""
    if not func.attrs or not func.attrs.get(_ATTR, 0):
        return func
    params = set(func.buffer_map.values())
    fresh = set()

    def collect(stmt):
        if isinstance(stmt, tir.Block):
            fresh.update(stmt.alloc_buffers)

    tir.stmt_functor.post_order_visit(func.body, collect)
    analyzer = arith.Analyzer()
    noalias = bool(func.attrs.get("tir.noalias", 0))

    def rewrite(loop):
        return _rewrite(loop, fresh, params, noalias, analyzer)

    body = tir.stmt_functor.ir_transform(func.body, None, rewrite, ["tir.For"])
    return func.with_body(body)
