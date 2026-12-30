from collections.abc import Callable, Sequence
from contextlib import ExitStack
from functools import wraps
from types import TracebackType
from typing import Any, ParamSpec, TypeVar, cast

import torch

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    CROSS_ENTROPY_TAG,
    RMS_NORM_TAG,
    StageControllerMode,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.dx_linear import Linear
from ydt_core.experimental.distributed.pipeline_parallel.resources import (
    ResourceInput,
    normalize_resources,
)
from ydt_core.experimental.distributed.pipeline_parallel.utils import (
    detach_tensors,
    find_real_init,
    list_wrap_tensor,
)

from .dispatch_guard import (
    allow_pp_tensor_operations,
    register_pp_boundary_outputs,
)
from .materialization import dematerialize_collection, materialize_collection
from .stage_controller import StageController, get_global_rank
from .utils import (
    FuncWrapper,
    ReconstructionSpec,
    flatten_collection,
    group_args_kwargs,
    unflatten_collection,
)

NO_METHOD_MODIFICATION_TAGS: list[str] = []

METHODS_TO_MODIFY = [
    ["forward", "__call__"],
]


def has_gradw(module: torch.nn.Module) -> bool:
    return hasattr(module, "gradw_kwargs") and module.gradw_kwargs is not None


class RegisterActivationsHook(torch.autograd.graph.saved_tensors_hooks):
    def __init__(self, stage_id: str, micro_batch_idx: int | None = None) -> None:
        self.stage_id = stage_id
        self.micro_batch_idx = micro_batch_idx
        self.stage_controller = StageController()

        disable_pack_hook = cast(
            "Callable[[Callable[[torch.Tensor], torch.Tensor]], Callable[[torch.Tensor], torch.Tensor]]",
            torch.compiler.disable,
        )

        @disable_pack_hook
        def pack_hook(x: torch.Tensor) -> torch.Tensor:
            x_detached = x.detach()
            mode = self.stage_controller.get_mode()
            if (
                mode == StageControllerMode.GATHER_META
                and not torch.compiler.is_compiling()
            ):
                self.stage_controller.register_activation_meta(
                    self.stage_id, x_detached
                )
            return x_detached

        def unpack_hook(x: torch.Tensor) -> torch.Tensor:
            return x

        super().__init__(pack_hook, unpack_hook)


class ProfileContext:
    """Open/close a profiler window keyed by ``(module_id, stage_type)``.

    Profiling deliberately ignores ``stage_id`` (per-call-site identity):
    samples are aggregated by ``(fn_str, stage_type, config_hash)`` so two
    instances of the same module class with the same constructor dimensions
    collapse into one bucket regardless of which call site produced them.
    """

    def __init__(self, fn_str: str, stage_type: StageType, module_id: str) -> None:
        self.fn_str = fn_str
        self.stage_type = stage_type
        self.module_id = module_id
        self.stage_controller = StageController()

    def __enter__(self) -> None:
        self._owns_profiler = False
        if self.stage_controller.get_mode() == StageControllerMode.PROFILING:
            # Barrier BEFORE starting the profiler/timer so that the measured
            # interval excludes inter-rank skew (which would inflate CPU std).
            torch.distributed.barrier()
            if get_global_rank() == 0:
                self._owns_profiler = self.stage_controller.enter_module_profiler(
                    self.module_id, self.fn_str, self.stage_type
                )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self.stage_controller.get_mode() == StageControllerMode.PROFILING:
            if get_global_rank() == 0 and self._owns_profiler:
                self.stage_controller.exit_module_profiler(
                    self.module_id, self.stage_type
                )
            torch.distributed.barrier()
        del exc_type, exc_val, exc_tb


class EnterPPModuleContext:
    """Context manager indicating execution inside a PP module.

    This context manager signals to the stage controller that execution is currently
    inside a pipeline parallelism module, which means that the original forward method must be invoked.
    It helps avoid PP logic branches when already inside a PP module.
    """

    def __init__(self) -> None:
        self.stage_controller = StageController()

    def __enter__(self) -> None:
        self.stage_controller.enter_pp_module()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.stage_controller.exit_pp_module()


class MetaForwardPhaseContext:
    """Composite context for meta-forward phase in WrapDetach.backward.

    ``stage_id`` is forwarded only to :class:`RegisterActivationsHook` (which
    keys saved-activation metadata per call site); ``module_id`` drives the
    profiler.
    """

    def __init__(
        self,
        stage_id: str,
        fn: Callable[..., Any],
        device: torch.device,
        module_id: str,
    ) -> None:
        self.stage_id = stage_id
        self.fn = fn
        self.device = device
        self.module_id = module_id

    def __enter__(self) -> "MetaForwardPhaseContext":
        self._stack = ExitStack()
        self._stack.enter_context(
            ProfileContext(
                str(self.fn),
                stage_type=StageType.FORWARD,
                module_id=self.module_id,
            )
        )
        self._stack.enter_context(torch.enable_grad())
        self._stack.enter_context(RegisterActivationsHook(self.stage_id))
        self._stack.enter_context(EnterPPModuleContext())
        self._stack.enter_context(torch.device(self.device))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._stack.__exit__(exc_type, exc_val, exc_tb)


def find_original_params(
    param_list: list[torch.Tensor], module: torch.nn.Module
) -> list[torch.Tensor]:
    if not isinstance(module, torch.nn.Module):
        return param_list
    param_list_new: list[torch.Tensor] = []
    actual_params = list(module.parameters())
    for actual_param in actual_params:
        for param in param_list:
            if param.data_ptr() == actual_param.data_ptr():
                param_list_new.append(actual_param)
                break
    return param_list_new


def run_grad_w(
    modules: Sequence[torch.nn.Module],
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    outputs_list: list[torch.Tensor] = []
    inputs_list: list[torch.Tensor] = []
    param_list: list[torch.Tensor] = []
    for module in modules:
        module_param_list = []
        for inner_module in getattr(module, "modules", lambda: [])():
            if has_gradw(inner_module):
                kwargs = inner_module.gradw_kwargs[0]
                func, inputs = kwargs["grad_w_func"], kwargs["inputs"]

                outputs = list_wrap_tensor(func(*inputs))

                outputs_list.extend(outputs)
                inputs_list.extend(inputs)
                module_param_list.extend(kwargs["params"])
                inner_module.gradw_kwargs = []
        module_param_list = find_original_params(module_param_list, module)
        param_list.extend(module_param_list)
    return inputs_list, outputs_list, param_list


def _analysis_operation[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    @wraps(fn)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        state = StageController().analysis_state
        if state is None:
            raise RuntimeError("PP materialization requires an active analysis context")
        state.track_tensor_aliases((args, kwargs))
        with state.operation():
            return fn(*args, **kwargs)

    return wrapped


class WrapDetach(torch.autograd.Function):
    """Autograd function for wrapping and detaching tensors in PP modules.

    This custom autograd function registers input/output metadata for pipeline
    parallelism modules during forward and backward passes. It detaches inputs/outputs
    to isolate execution of each forward/backward for profiling purposes yet
    preserves original tensors objects to maintain module relationships.

    A fresh ``stage_id`` is generated on every ``.apply`` call (i.e. for every
    forward call site) and is shared with the matching BACKWARD/GRAD_W via
    ``ctx``. ``module_id`` identifies the underlying module instance and is
    therefore stable across multiple call sites; it is forwarded down to
    ``register_forward_stage`` so the recorded :class:`StageMeta` knows which
    module owns the parameters.
    """

    @staticmethod
    @_analysis_operation
    def forward(
        ctx: Any,
        module_id: str,
        fn: Callable[..., Any],
        grad_enabler_tensor: torch.Tensor | None,
        args_kwargs_spec: ReconstructionSpec,
        input_non_tensors: list[Any],
        *input_tensors: torch.Tensor,
    ) -> object:
        # Detach inputs to separate computational graphs
        ctx.set_materialize_grads(False)
        stage_controller = StageController()
        device = stage_controller.get_device()
        state = stage_controller.analysis_state
        assert state is not None
        stage_id = stage_controller.generate_stage_id()
        input_tensors_materialized = materialize_collection(
            detach_tensors(input_tensors), device, state=state
        )
        input_non_tensors_materialized = materialize_collection(
            input_non_tensors, device, state=state
        )
        args, kwargs = unflatten_collection(
            input_tensors, input_non_tensors, args_kwargs_spec
        )
        args_materialized, kwargs_materialized = unflatten_collection(
            input_tensors_materialized, input_non_tensors_materialized, args_kwargs_spec
        )

        with EnterPPModuleContext():
            with ProfileContext(
                str(fn),
                stage_type=StageType.FORWARD_NO_GRAD,
                module_id=module_id,
            ):
                with torch.device(device):
                    with torch.enable_grad():
                        outputs: list[Any] = list_wrap_tensor(
                            fn(*args_materialized, **kwargs_materialized)
                        )
        output_requires_grad = [
            isinstance(output, torch.Tensor) and output.requires_grad
            for output in outputs
        ]
        outputs = dematerialize_collection(list(detach_tensors(outputs)), state=state)
        ctx.mark_non_differentiable(
            *[
                output
                for output, requires_grad in zip(
                    outputs, output_requires_grad, strict=True
                )
                if isinstance(output, torch.Tensor) and not requires_grad
            ]
        )
        dematerialize_collection(args_materialized, state=state)
        dematerialize_collection(kwargs_materialized, state=state)
        stage_controller.register_forward_stage(
            stage_id, module_id, args, kwargs, outputs, fn
        )
        ctx.fn = fn
        ctx.input_tensors = input_tensors
        ctx.input_non_tensors = input_non_tensors
        ctx.args_kwargs_spec = args_kwargs_spec
        ctx.module_id = module_id
        ctx.stage_id = stage_id
        ctx.output_requires_grad = output_requires_grad
        if len(outputs) == 1:
            return outputs[0]
        return (*outputs,)

    @staticmethod
    @_analysis_operation
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor | None
    ) -> tuple[None | torch.Tensor, ...]:
        output_grad_indices = [
            index
            for index, (requires_grad, grad) in enumerate(
                zip(ctx.output_requires_grad, grad_outputs, strict=True)
            )
            if requires_grad and isinstance(grad, torch.Tensor)
        ]
        selected_grad_outputs = [grad_outputs[index] for index in output_grad_indices]
        output_grads = [grad for grad in selected_grad_outputs if grad is not None]
        stage_controller = StageController()
        stage_id = ctx.stage_id
        module_id = ctx.module_id
        fn = ctx.fn
        input_tensors = ctx.input_tensors
        input_non_tensors = ctx.input_non_tensors
        args_kwargs_spec = ctx.args_kwargs_spec

        device = stage_controller.get_device()
        state = stage_controller.analysis_state

        assert state is not None
        state.track_tensor_aliases((input_tensors, input_non_tensors))

        # Materialize all entities
        input_tensors_materialized = materialize_collection(
            detach_tensors(input_tensors), device, state=state
        )
        input_non_tensors_materialized = materialize_collection(
            input_non_tensors, device, state=state
        )
        args_materialized, kwargs_materialized = unflatten_collection(
            input_tensors_materialized, input_non_tensors_materialized, args_kwargs_spec
        )

        _, modules, _ = group_args_kwargs(args_materialized, kwargs_materialized)
        grad_outputs_materialized = materialize_collection(
            output_grads, device, state=state
        )

        # Zero param grads before backward so we can reliably detect which params
        # had their gradients computed by THIS backward call (not a previous stage's).
        for module in modules:
            if hasattr(module, "zero_grad"):
                module.zero_grad(set_to_none=True)

        # Run Forward
        with MetaForwardPhaseContext(stage_id, fn, device, module_id):
            outputs = list_wrap_tensor(fn(*args_materialized, **kwargs_materialized))

        # Run Backward
        outputs_with_grad = [outputs[index] for index in output_grad_indices]
        with ProfileContext(
            str(fn), stage_type=StageType.BACKWARD, module_id=module_id
        ):
            with EnterPPModuleContext():
                torch.autograd.backward(outputs_with_grad, grad_outputs_materialized)

        # Run grad W
        with ProfileContext(str(fn), stage_type=StageType.GRAD_W, module_id=module_id):
            grad_w_inputs, grad_w_outputs, grad_w_params = run_grad_w(modules)

        grad_inputs = [input.grad for input in input_tensors_materialized]
        for input in input_tensors_materialized:
            input.grad = None
        dematerialize_collection(input_tensors_materialized, state=state)
        # grad_inputs_dematerialized = dematerialize_collection(grad_inputs)
        # Register backward and gradw stage metadata. Pass the original
        # (meta-registered) forward inputs aligned with their grads so backward
        # registration can route param-input grads to GRAD and activation-input
        # grads to BWD_OUTPUT.
        stage_controller.register_backward_stage(
            stage_id, modules, output_grads, input_tensors, grad_inputs, grad_w_inputs
        )

        if grad_w_inputs:
            stage_controller.register_gradw_stage(
                stage_id,
                grad_w_inputs,
                grad_w_outputs,
                grad_w_params,
            )

        dematerialize_collection(args_materialized, state=state)
        dematerialize_collection(kwargs_materialized, state=state)

        # Link storage metadata for meta and real tensors, which will have the same storage during runtime
        stage_controller.link_storages(input_tensors, input_tensors_materialized)
        stage_controller.link_storages(output_grads, grad_outputs_materialized)
        # stage_controller.link_storages(grad_inputs_dematerialized, grad_inputs)

        # Set gradients attr for the forward inputs metadata as grad_inputs metadata
        stage_controller.set_grad_meta(input_tensors, grad_inputs)

        return None, None, None, None, None, *grad_inputs


def inject_gradw_modules(module: torch.nn.Module) -> None:
    for sub_module in module.modules():
        if isinstance(sub_module, torch.nn.Linear):
            sub_module.__class__ = Linear
            cast("Linear", sub_module).post_init()


T = TypeVar("T", bound=torch.nn.Module)
_T = TypeVar("_T")
_P = ParamSpec("_P")
_R = TypeVar("_R")


# NOTE: pp logic will be added later
def pp_module_factory(
    physical_resource: ResourceInput = None,
    op_name: str | None = None,
    enable_gradw: bool = False,
    *,
    physical_resources: list[str] | tuple[str, ...] | None = None,
) -> Callable[[type[T]], type[T]]:
    """Decorator function for PP, which wraps modules to register all needed information for PP.

    pp_module wraps and overrides __init__ and forward/_call__ methods of the input module.
    Thus the behavior depends on global stage_controller, which manages all the needed information for PP.
    When stage_controller is in and idle mode(StageControllerMode.IDLE) or module is nested inside another PP module,
    invokes original module's methods.
    """
    resources = normalize_resources(
        physical_resource, physical_resources=physical_resources
    )

    def pp_module(module: type[T]) -> type[T]:
        stage_controller = StageController()
        old_init = find_real_init(module)
        assert old_init is not None

        @wraps(old_init)
        def wrap_init(self: Any, *args: Any, **kwargs: Any) -> None:
            if stage_controller.need_original_method_call():
                old_init(self, *args, **kwargs)
                if enable_gradw and stage_controller.gradw_enabled():
                    inject_gradw_modules(self)
                return
            if op_name in NO_METHOD_MODIFICATION_TAGS:
                old_init(self, *args, **kwargs)
                if enable_gradw and stage_controller.gradw_enabled():
                    inject_gradw_modules(self)
                stage_controller.register_pp_module(
                    self,
                    module,
                    args,
                    kwargs,
                    resources,
                    op_name=op_name,
                    enable_gradw=enable_gradw,
                )
                return
            with EnterPPModuleContext():
                old_init(self, *args, **kwargs)
                if enable_gradw and stage_controller.gradw_enabled():
                    inject_gradw_modules(self)
                stage_controller.register_pp_module(
                    self,
                    module,
                    args,
                    kwargs,
                    resources,
                    op_name=op_name,
                    enable_gradw=enable_gradw,
                )

        def forward_wrapper(original_method: Callable[..., Any]) -> Callable[..., Any]:
            @wraps(original_method)
            def forward(self: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
                if stage_controller.need_original_method_call():
                    return original_method(self, *args, **kwargs)

                with allow_pp_tensor_operations():
                    # Find parameters that require gradients.
                    # Its a hack to enforce gradient flow through autograd function in case if input tensors don't require grad.
                    # Example: wrapping around nn.Embedding
                    params_need_grad = any(
                        p.requires_grad
                        for p in getattr(self, "parameters", lambda: [])()
                    )
                    grad_enabler_tensor = torch.empty(0).requires_grad_(
                        params_need_grad
                    )
                    call_args = [self, *args]
                    module_id = stage_controller.get_module_id(self)
                    input_tensors, input_non_tensors, spec = flatten_collection(
                        [call_args, kwargs]
                    )
                    out = cast(
                        "Callable[..., object]",
                        WrapDetach.apply,
                    )(
                        module_id,
                        original_method,
                        grad_enabler_tensor,
                        spec,
                        input_non_tensors,
                        *input_tensors,
                    )
                    register_pp_boundary_outputs(
                        out,
                        module_id=str(module_id),
                        producer=original_method.__qualname__,
                    )
                    return out

            return forward

        setattr(module, "__init__", wrap_init)  # noqa: B010 - method replacement, not a callable field
        if op_name in (CROSS_ENTROPY_TAG, RMS_NORM_TAG):
            method = "__call__"
            new_fn = forward_wrapper(getattr(module, method))
            setattr(module, method, new_fn)
            return module

        if op_name in NO_METHOD_MODIFICATION_TAGS:
            return module

        for method_queue in METHODS_TO_MODIFY:
            for method in method_queue:
                if hasattr(module, method):
                    new_fn = forward_wrapper(getattr(module, method))
                    setattr(module, method, new_fn)
                    break

        return module

    return pp_module


def pp_cpu_object_factory(
    object_tag: str | None = None,
) -> Callable[[type[_T]], type[_T]]:
    def cpu_object(module: type[_T]) -> type[_T]:
        stage_controller = StageController()
        old_init = find_real_init(module)
        assert old_init is not None

        def wrap_init(self: Any, *args: Any, **kwargs: Any) -> None:
            if stage_controller.need_original_method_call():
                old_init(self, *args, **kwargs)
                return
            old_init(self, *args, **kwargs)
            stage_controller.register_cpu_object(
                self,
                list(args),
                kwargs,
                object_tag=object_tag,
            )

        setattr(module, "__init__", wrap_init)  # noqa: B010 - method replacement, not a callable field
        return module

    return cpu_object


def pp_func_factory(
    physical_resource: ResourceInput = None,
    op_name: str | None = None,
    *,
    physical_resources: list[str] | tuple[str, ...] | None = None,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    stage_controller = StageController()
    resources = normalize_resources(
        physical_resource, physical_resources=physical_resources
    )
    func_module_wrapper = pp_module_factory(resources)(FuncWrapper)

    def pp_func(func: Callable[_P, _R]) -> Callable[_P, _R]:
        # FQN is stored as the FuncWrapper constructor arg (pickle-safe).
        # Computed at decoration time; the module attribute is replaced with
        # ``wrapper`` immediately after, so the FQN later resolves to ``wrapper``.
        fn_fqn = f"{func.__module__}.{func.__qualname__}"

        @wraps(func)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            if stage_controller.need_original_method_call():
                return func(*args, **kwargs)

            with allow_pp_tensor_operations():
                func_wrapper = stage_controller.get_func_wrapper(
                    fn_fqn,
                    func_module_wrapper,
                    op_name=op_name,
                    physical_resource=resources,
                )
                module_id = stage_controller.get_module_id(func_wrapper)
                input_tensors, input_non_tensors, spec = flatten_collection(
                    [args, kwargs]
                )
                out = cast(
                    "Callable[..., object]",
                    WrapDetach.apply,
                )(module_id, func, None, spec, input_non_tensors, *input_tensors)
                register_pp_boundary_outputs(
                    out,
                    module_id=str(module_id),
                    producer=func.__qualname__,
                )
                return cast("_R", out)

        return wrapper

    return pp_func
