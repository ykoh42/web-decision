"""Canonicalize model-local TVM host shape helpers for reproducible builds."""

from hashlib import sha256

import tvm
import tvm_ffi
from canonical_shape_stores import canonical_stores
from tvm import relax, tirx
from tvm.relax.expr_functor import PyExprMutator


@relax.expr_functor.mutator
class ReplaceHelpers(PyExprMutator):
    def __init__(self, module, replacements):
        super().__init__(module)
        self.replacements = replacements

    def visit_global_var_(self, value):
        return self.replacements.get(value, value)


def shape_helper(symbol, func):
    if not isinstance(func, tirx.PrimFunc) or not func.attrs:
        return None
    if not func.attrs.get("tirx.is_host_func"):
        return None
    if (
        not symbol.name_hint.removeprefix("shape_func").isdigit()
        and symbol.name_hint != "shape_func"
    ):
        return None
    export = func.attrs.get("global_symbol")
    if export is not None and export != symbol.name_hint:
        raise ValueError("Unexpected exported helper name")
    return func.without_attr("global_symbol") if export is not None else func


def register_helper(func, entries, registry, context):
    key = sha256(func.script().encode()).hexdigest()[:24]
    if key not in entries:
        name = "gemma_shape_" + key
        stable = registry.add_func(func, name)
        if stable.name_hint != name:
            raise ValueError("Unexpected deduplication while assigning a stable name")
        entries[key] = stable, func
        context[stable] = func.with_attr("global_symbol", name)
    stable, canonical = entries[key]
    if not tvm_ffi.structural_equal(func, canonical):
        raise ValueError("Textual shape helper hash collision")
    return stable


@tvm.transform.module_pass(opt_level=0)
def stable_helpers(module, ctx):
    module = canonical_stores(module)
    context = module.clone()
    registry = relax.BlockBuilder()
    entries = {}
    replacements = {}
    for symbol, func in module.functions_items():
        helper = shape_helper(symbol, func)
        if helper is not None:
            replacements[symbol] = register_helper(helper, entries, registry, context)

    replace = ReplaceHelpers(context, replacements)
    remaining = {
        symbol: replace.visit_expr(func) if isinstance(func, relax.Function) else func
        for symbol, func in module.functions_items()
        if symbol not in replacements
    }
    for stable, func in entries.values():
        remaining[stable] = func.with_attr("global_symbol", stable.name_hint)
    return tvm.IRModule(remaining, attrs=module.attrs, global_infos=module.global_infos)
