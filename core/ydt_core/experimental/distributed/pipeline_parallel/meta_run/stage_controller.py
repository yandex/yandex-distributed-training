from __future__ import annotations

import contextlib
import os
import threading
from typing import TYPE_CHECKING, Any, ClassVar, Concatenate

import torch

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    DTYPE_MAP,
    ModuleId,
    SourceType,
    StageControllerMode,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.utils import list_wrap_tensor
from ydt_core.jaxtyping import jaxtyping_disable

from .materialization import AnalysisState
from .meta_object_manager import MetaObjectManager, PPMetaObjectsInfo
from .profiling import ProfilerManager, ProfilingKind
from .profiling.manager import compute_module_config_hash
from .stage_registration_handler import StageRegistrationHandler

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from ydt_core.experimental.distributed.pipeline_parallel.resources import (
        ResourceInput,
    )
    from ydt_core.experimental.distributed.pipeline_parallel.tensor_ops import (
        TensorOperations,
    )

    from .utils import FuncWrapper

TMP_PATH = "./tmp"


def get_global_rank() -> int:
    rank = os.environ.get("RANK", None)
    if rank is not None:
        return int(rank)
    else:
        return 0


def check_if_meta_run[**P](
    func: Callable[Concatenate[StageController, P], None],
) -> Callable[Concatenate[StageController, P], None]:
    def wrapper(self: StageController, /, *args: P.args, **kwargs: P.kwargs) -> None:
        if self.get_mode() == StageControllerMode.GATHER_META:
            func(self, *args, **kwargs)

    return wrapper


class StageControllerGlobalState:
    """Manages the global state of the stage controller.

    This class maintains the current mode, device, dtype, and nesting state of
    the pipeline parallelism execution. It provides methods to modify and query
    these global state variables.
    """

    def __init__(self) -> None:
        self.mode: StageControllerMode = StageControllerMode.IDLE
        self.inside_pp_module: bool = False
        self.device: torch.device = torch.device("cpu")
        self.dtype: torch.dtype = torch.float32
        self.fp8: bool = False
        self.enable_gradw = False

    def clear(self) -> None:
        self.mode = StageControllerMode.IDLE
        self.inside_pp_module = False

    def enter_pp_module(self) -> None:
        self.inside_pp_module = True

    def exit_pp_module(self) -> None:
        self.inside_pp_module = False

    def get_mode(self) -> StageControllerMode:
        return self.mode

    def set_mode(self, mode: StageControllerMode) -> None:
        self.mode = mode


class StageController:
    """Main controlling entity for pipeline parallelism.

    This class orchestrates the entire pipeline parallelism process, managing
    metadata collection, profiling, and stage registration. It serves as the
    central hub for coordinating all pipeline parallelism operations during meta run.
    """

    _instance: ClassVar[StageController | None] = None

    def __new__(cls) -> StageController:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if hasattr(self, "_initialized"):
            return
        self.meta_object_manager: MetaObjectManager = MetaObjectManager()
        self.profiler_manager: ProfilerManager = ProfilerManager()
        self.stage_registration_handler: StageRegistrationHandler = (
            StageRegistrationHandler(self.meta_object_manager)
        )
        self._state: StageControllerGlobalState = StageControllerGlobalState()
        self.analysis_state: AnalysisState | None = None
        self._analysis_lock = threading.Lock()
        self._initialized = True
        self.current_func_idx = 0
        self.func_wrapper_list: list[FuncWrapper] = []
        # Monotonic counter for ``stage_id``: a fresh id is generated on
        # every ``WrapDetach.apply`` (per forward call site) and shared with
        # the matching BACKWARD/GRAD_W via ``ctx``. This decouples stage
        # keying from module-instance identity so a module called from N
        # places produces N distinct ``pp_stages_meta`` entries.
        self._next_stage_id: int = 0

    @contextlib.contextmanager
    def analysis_context(
        self, operations: TensorOperations
    ) -> Generator[AnalysisState, None, None]:
        if not self._analysis_lock.acquire(blocking=False):
            raise RuntimeError(
                "Nested or concurrent PP analysis runs are not supported"
            )
        previous = self.analysis_state
        state = None
        try:
            state = AnalysisState(operations)
            self.analysis_state = state
            yield state
        finally:
            if state is not None:
                state.clear()
            self.analysis_state = previous
            self._analysis_lock.release()

    def clear(self) -> None:
        self._state.clear()

    def clear_state_cache(self) -> None:
        self._state.clear()

    def hard_reset(self) -> None:
        """Reset all singleton-managed PP meta state.

        This should be used before starting a new meta run to avoid stale
        metadata/profiler state leaking between runs.
        """
        # Best-effort cleanup of temporary profiler artifacts from previous runs.
        self.profiler_manager.clear_profilers()
        # Re-create managers to drop all previously registered metadata/state.
        self.meta_object_manager = MetaObjectManager()
        self.stage_registration_handler = StageRegistrationHandler(
            self.meta_object_manager
        )
        self.profiler_manager = ProfilerManager()
        self._state = StageControllerGlobalState()
        self._next_stage_id = 0
        self.current_func_idx = 0
        self.func_wrapper_list.clear()

    def set_device(self, device: torch.device) -> None:
        self._state.device = device

    def set_dtype(self, dtype: str | torch.dtype) -> None:
        if isinstance(dtype, str):
            dtype = DTYPE_MAP[dtype]
        self._state.dtype = dtype

    def set_fp8(self, fp8: bool) -> None:
        self._state.fp8 = fp8

    def get_device(self) -> torch.device:
        return self._state.device

    def set_enable_gradw(self, enable_gradw: bool) -> None:
        self._state.enable_gradw = enable_gradw

    def get_dtype(self) -> torch.dtype:
        return self._state.dtype

    def get_fp8(self) -> bool:
        return self._state.fp8

    def set_configuration_params(
        self,
        device: torch.device,
        param_dtype: torch.dtype,
        gradw_enabled: bool,
        fp8_enabled: bool,
        local_world_size: int | None = None,
    ) -> None:
        self.set_device(device)
        self.set_dtype(param_dtype)
        self.set_enable_gradw(gradw_enabled)
        self.set_fp8(fp8_enabled)
        self.meta_object_manager.local_world_size = local_world_size

    def gradw_enabled(self) -> bool:
        return self._state.enable_gradw

    def get_mode(self) -> StageControllerMode:
        return self._state.get_mode()

    def set_mode(self, mode: StageControllerMode) -> None:
        self._state.set_mode(mode)
        # self.current_func_idx = 0

    def populate_prefixes(self, model: torch.nn.Module) -> None:
        for name, module in model.named_modules():
            if self.meta_object_manager.is_module_registered(module):
                self.meta_object_manager.get_module_metadata(module).prefix = name

    def register_pp_module(
        self,
        module: torch.nn.Module,
        module_cls: type[torch.nn.Module],
        args: Sequence[Any],
        kwargs: dict[str, Any],
        physical_resource: ResourceInput,
        op_name: str | None = None,
        enable_gradw: bool = False,
    ) -> ModuleId:
        module_meta = self.meta_object_manager.create_module_metadata(
            module,
            module_cls,
            args,
            kwargs,
            physical_resource,
            op_name=op_name,
            enable_gradw=enable_gradw,
        )
        return module_meta.id

    def register_cpu_object(
        self,
        object: Any,
        args: list[Any] | None = None,
        kwargs: dict[str, Any] | None = None,
        object_tag: str | None = None,
    ) -> None:
        self.stage_registration_handler.register_cpu_object(
            object, args, kwargs, object_tag
        )

    def register_activation_meta(self, stage_id: str, tensor: torch.Tensor) -> None:
        self.stage_registration_handler.register_activation_meta(stage_id, tensor)

    def get_module_id(self, module: torch.nn.Module) -> ModuleId:
        # Accounting for multiple module reusages
        module_meta = self.meta_object_manager.get_module_metadata(module)
        return module_meta.id

    def generate_stage_id(self) -> str:
        """Allocate the next unique ``stage_id`` for a forward call site."""
        sid = str(self._next_stage_id)
        self._next_stage_id += 1
        return sid

    def get_func_wrapper(
        self,
        fn_fqn: str,
        func_module_wrapper: type[FuncWrapper],
        op_name: str | None = None,
        physical_resource: ResourceInput = None,
    ) -> FuncWrapper:
        if self.current_func_idx == len(self.func_wrapper_list):
            self.func_wrapper_list.append(
                func_module_wrapper(
                    fn_fqn, op_name=op_name, physical_resource=physical_resource
                )
            )
        func_wrapper = self.func_wrapper_list[self.current_func_idx]
        self.current_func_idx += 1
        return func_wrapper

    @check_if_meta_run
    def set_grad_meta(
        self, tensors: Sequence[Any], grads: Sequence[torch.Tensor | None]
    ) -> None:
        self.stage_registration_handler.set_grad_meta(tensors, grads)

    @check_if_meta_run
    def link_storages(
        self, tensors: Sequence[torch.Tensor], tensors_override: Sequence[torch.Tensor]
    ) -> None:
        self.stage_registration_handler.link_storages(tensors, tensors_override)

    @check_if_meta_run
    def register_params(self, module: torch.nn.Module) -> None:
        self.stage_registration_handler.register_params(module)

    @check_if_meta_run
    def register_model_params(self, model: torch.nn.Module) -> None:
        for module in model.modules():
            if not self.meta_object_manager.is_module_registered(module):
                continue
            self.register_params(module)

    @check_if_meta_run
    def register_forward_stage(
        self,
        stage_id: str,
        module_id: ModuleId,
        args: Sequence[Any],
        kwargs: dict[str, Any],
        outputs: Sequence[Any],
        fn: Callable[..., Any],
    ) -> None:
        self.stage_registration_handler.register_forward_stage(
            stage_id, module_id, args, kwargs, outputs, fn
        )

    @check_if_meta_run
    def register_backward_stage(
        self,
        stage_id: str,
        modules: Sequence[torch.nn.Module],
        inputs: Sequence[torch.Tensor],
        input_tensors: Sequence[torch.Tensor],
        input_grads: Sequence[torch.Tensor | None],
        gradw_activations: list[torch.Tensor],
    ) -> None:
        self.stage_registration_handler.register_backward_stage(
            stage_id, modules, inputs, input_tensors, input_grads, gradw_activations
        )

    @check_if_meta_run
    def register_gradw_stage(
        self,
        stage_id: str,
        inputs: Sequence[torch.Tensor],
        outputs: Sequence[Any],
        params: list[torch.Tensor],
    ) -> None:
        self.stage_registration_handler.register_gradw_stage(
            stage_id, inputs, outputs, params
        )

    def need_original_method_call(self) -> bool:
        if torch.compiler.is_compiling():
            return True
        return (
            self.get_mode() in (StageControllerMode.IDLE, StageControllerMode.RUN)
            or self._state.inside_pp_module
        )

    def pp_enabled(self) -> bool:
        return self.get_mode() not in (
            StageControllerMode.IDLE,
            StageControllerMode.RUN,
        )

    def enter_module_profiler(
        self,
        module_id: ModuleId,
        fn_str: str,
        type: StageType,
    ) -> bool:
        # Profiling is keyed by ``module_id`` alone: ``module_id`` is stable
        # across modes (GATHER_META and PROFILING share the same
        # MetaObjectManager singleton) and aggregation collapses by
        # ``(fn_str, type, config_hash)`` regardless of call site, so
        # ``stage_id`` would not add information here.
        module_meta = self.meta_object_manager.modules_meta.get(module_id)
        config_hash = (
            compute_module_config_hash(module_meta) if module_meta is not None else ""
        )
        return self.profiler_manager.enter_module_profiler(
            module_id, fn_str, type, config_hash
        )

    def exit_module_profiler(self, module_id: ModuleId, type: StageType) -> None:
        self.profiler_manager.exit_module_profiler(module_id, type)

    def register_batch_inputs(self, inputs: dict[str, Any]) -> None:
        if self.analysis_state is not None:
            self.analysis_state.protect(inputs)
        self.stage_registration_handler.register_batch_inputs(inputs)

    def register_inputs(self, inputs: list[torch.Tensor] | torch.Tensor) -> None:
        if self.analysis_state is not None:
            self.analysis_state.protect(inputs)
        self.stage_registration_handler.register_inputs(list_wrap_tensor(inputs))

    def get_meta_objects_info(self) -> PPMetaObjectsInfo:
        return self.meta_object_manager.get_meta_objects_info()

    def print_profiler_info(self) -> None:
        self.profiler_manager.print_profiler_info()

    def begin_profile_pass(
        self,
        kind: ProfilingKind,
        total_iterations: int = 1,
        *,
        dump_artifacts: bool = True,
    ) -> None:
        self.profiler_manager.begin_pass(
            kind, total_iterations=total_iterations, dump_artifacts=dump_artifacts
        )

    def end_profile_iteration(self) -> None:
        self.profiler_manager.end_iteration()

    def print_profile_pass_averages(
        self, top_operations_count: int, top_allocations_count: int
    ) -> None:
        self.profiler_manager.print_pass_averages(
            top_operations_count=top_operations_count,
            top_allocations_count=top_allocations_count,
        )

    def enter_pp_module(self) -> None:
        self._state.enter_pp_module()

    def exit_pp_module(self) -> None:
        self._state.exit_pp_module()

    @contextlib.contextmanager
    def gather_meta_context(self) -> Generator[None, None, None]:
        old_mode = self.get_mode()
        try:
            self.set_mode(StageControllerMode.GATHER_META)
            with jaxtyping_disable(), torch.device("meta"):
                yield
        finally:
            self.set_mode(old_mode)

    @contextlib.contextmanager
    def profile_context(self) -> Generator[None, None, None]:
        old_mode = self.get_mode()
        try:
            self.set_mode(StageControllerMode.PROFILING)
            self.current_func_idx = 0
            with jaxtyping_disable(), torch.device("meta"):
                yield
            self.end_profile_iteration()
        finally:
            self.set_mode(old_mode)


def is_pp_meta_run() -> bool:
    """Check if the current context is inside a pp meta-run."""
    return StageController().get_mode() in (
        StageControllerMode.GATHER_META,
        StageControllerMode.PROFILING,
    )


def annotate_dynamic_tensor(
    tensor: torch.Tensor, dynamic_group_name: str
) -> torch.Tensor:
    stage_controller = StageController()
    if stage_controller.get_mode() != StageControllerMode.GATHER_META:
        return tensor
    tensor_meta = stage_controller.meta_object_manager.create_tensor_metadata(
        tensor, source=SourceType.FWD_OUTPUT
    )
    tensor_meta.dynamic_group_name = dynamic_group_name
    if tensor_meta.grad is not None:
        tensor_meta.grad.dynamic_group_name = dynamic_group_name
    return tensor
