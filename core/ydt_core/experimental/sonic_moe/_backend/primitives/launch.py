# ruff: noqa: I001, RUF005
# mypy: ignore-errors
# fmt: off

"""Local TVM-FFI launch ABI: dynamic leaves only, constexpr fields owned here.

CuTe's NamedTuple converter does not honor nested Constexpr annotations in
the pinned toolchain. Instead of patching that converter process-wide, this
adapter flattens runtime operands and reconstructs the original argument
objects inside a compile-time wrapper. Device scheduling/math are unchanged.
"""

from typing import get_origin, get_type_hints
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op, NumericMeta


class ArgumentTree:
    def __init__(self, arguments):
        self.paths = []
        self.templates = []

        def describe(value, path, annotation=None):
            if (
                value is None
                or get_origin(annotation) is cutlass.Constexpr
                or annotation is cutlass.Constexpr
                or isinstance(value, (int, bool, float, str, NumericMeta))
            ):
                return ('static', value)
            if isinstance(value, tuple):
                fields = getattr(type(value), '_fields', ())
                annotations = get_type_hints(type(value)) if fields else {}
                return (
                    'tuple',
                    type(value),
                    tuple(
                        describe(item, path + (i,), annotations.get(fields[i]) if fields else None)
                        for i, item in enumerate(value)
                    ),
                )
            index = len(self.paths)
            self.paths.append(path)
            self.templates.append(value)
            return ('dynamic', index)

        self.schema = describe(tuple(arguments), ())

    def flatten(self, arguments):
        values = []
        for path in self.paths:
            value = arguments
            for index in path:
                value = value[index]
            values.append(value)
        return tuple(values)

    @dsl_user_op
    def rebuild(self, values, *, loc=None, ip=None):
        def build(node):
            if node[0] == 'static':
                return node[1]
            if node[0] == 'dynamic':
                return values[node[1]]
            items = tuple(build(item) for item in node[2])
            return node[1](*items) if hasattr(node[1], '_fields') else items

        return build(self.schema)


class _GemmLaunch:
    def __init__(self, target, arguments):
        self.target = target
        self.arguments = ArgumentTree(arguments)

    @cute.jit
    def __call__(self, a: cute.Tensor, values: tuple, stream: cuda.CUstream):
        # EnvStream detection requires a top-level GPU tensor in this CuTe
        # version; do not hide all operands inside a TupleParam.
        args = self.arguments.rebuild((a, *values))
        self.target(*args[:7], stream, *args[7:])


class CompiledGemm:
    def __init__(self, compiled, arguments):
        self.compiled = compiled
        self.arguments = arguments

    def __call__(self, *args):
        values = self.arguments.flatten(args)
        return self.compiled(values[0], values[1:])


def compile_gemm(compiler, target, *args, options):
    """Compile the existing 7 common GEMM arguments + stream + optional SF ABI."""
    stream = args[7]
    launch = _GemmLaunch(target, (*args[:7], *args[8:]))
    values = tuple(launch.arguments.templates)
    assert launch.arguments.paths[0] == (0,), 'GEMM A must be the first dynamic operand'
    compiled = compiler(launch, values[0], values[1:], stream, options=options)
    return CompiledGemm(compiled, launch.arguments)
