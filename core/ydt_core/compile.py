import contextlib
from collections.abc import Generator
from typing import Literal, Self

import attrs
import torch
import torch.nn as nn

from ydt_core.jaxtyping import jaxtyping_disable


class CompiledModuleBase[CompileConfigT: CompileConfig](nn.Module):
    def apply_compile(self, config: CompileConfigT) -> Self:
        if not config.enable:
            self._compiled_call_impl = torch.compiler.disable(self._call_impl)  # type: ignore[no-untyped-call]
        else:
            self.compile(fullgraph=config.fullgraph, mode=config.mode)
        return self

    @contextlib.contextmanager
    def disable_compile(self) -> Generator[None, None, None]:
        compiled_call_impl = self._compiled_call_impl
        self._compiled_call_impl = None
        yield
        self._compiled_call_impl = compiled_call_impl


@attrs.define(slots=False)
class CompileConfig:
    enable: bool = False
    mode: Literal[
        "default",
        "reduce-overhead",
        "max-autotune",
        "max-autotune-no-cudagraphs",
    ] = "default"
    fullgraph: bool = False
    compiled_autograd: bool = False
    disable_freq: int | None = None
    recompile_limit: int | None = None
    enable_overlap_scheduling: bool | None = None

    @contextlib.contextmanager
    def context(self) -> Generator[None, None, None]:
        with (
            jaxtyping_disable(),
            (
                torch._dynamo.utils.maybe_enable_compiled_autograd(True)
                if self.compiled_autograd
                else contextlib.nullcontext()
            ),
        ):
            yield
