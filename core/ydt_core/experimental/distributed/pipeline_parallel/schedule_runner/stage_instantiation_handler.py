from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    SourceType,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import (
    CollectionMeta,
    CPUObjectMeta,
    ModuleMeta,
    StageMeta,
    TensorMeta,
)
from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.task_types import (
    DropTensorTask,
    FSDPTask,
    ModelStageTask,
    OptimizerStepTask,
    P2PTask,
    ScheduleTask,
)

from .instance_object_manager import InstanceObjectManager, PPInstanceObjectsInfo
from .shape_manager import DynamicShapeManager, DynamicShapeRoute
from .stages import (
    FSDPBindings,
    StageInstance,
    _ModelStageInstanceBase,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh

    from ydt_core.distributed.parallel_dims import ParallelDims
    from ydt_core.experimental.distributed.pipeline_parallel.fsdp import (
        PPFSDPOpProvider,
    )
    from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta_object_manager import (
        PPMetaObjectsInfo,
    )
    from ydt_core.experimental.distributed.pipeline_parallel.tensor_ops import (
        TensorOperations,
    )

    from .instance import ModuleInstance
    from .stream_manager import StreamManager
    from .yccl_manager import YCCLManager

type MetaSources = dict[SourceType, list[TensorMeta | CPUObjectMeta | ModuleMeta]]


class StageInstantiationHandler:
    """Here, instantiation refers to the process of creating instance objects from meta objects."""

    def __init__(
        self,
        meta_object_info: PPMetaObjectsInfo,
        schedule: Sequence[ScheduleTask],
        local_module_ids: Collection[str],
        n_microbatches: int,
        *,
        tensor_operations: TensorOperations | None = None,
    ) -> None:
        self.meta_object_info = meta_object_info
        self.instance_object_manager = InstanceObjectManager(
            meta_object_info, n_microbatches, tensor_operations=tensor_operations
        )
        self.schedule = schedule
        self.local_module_ids = local_module_ids
        self.n_microbatches = n_microbatches
        self.schedule_stage_list: list[StageInstance | None] = []
        self.fsdp_bindings_by_group: dict[str, FSDPBindings] = {}

    def initialize_fsdp_bindings(self) -> None:
        for bindings in self.fsdp_bindings_by_group.values():
            bindings.initialize()

    def _get_fsdp_bindings(
        self,
        fsdp_group_id: str,
        fsdp_provider: PPFSDPOpProvider | None,
        module_instances: list[ModuleInstance],
    ) -> FSDPBindings | None:
        if fsdp_provider is None:
            return None
        bindings = self.fsdp_bindings_by_group.get(fsdp_group_id)
        if bindings is None:
            bindings = FSDPBindings(fsdp_provider, module_instances)
            self.fsdp_bindings_by_group[fsdp_group_id] = bindings
        return bindings

    def instantiate_tensors(
        self,
        pp_gloo_group: dist.ProcessGroup | None = None,
        pp_rank: int = 0,
        shape_broadcast_order: list[DynamicShapeRoute] | None = None,
    ) -> None:
        for mbs_id in range(self.n_microbatches):
            for _, tensor_meta in self.meta_object_info.tensor_meta_items():
                self.instance_object_manager.create_tensor_instance_from_meta_with_grad(
                    tensor_meta, mbs_id
                )
        for (
            _,
            mbs_id,
        ), tensor_instance in self.instance_object_manager.tensor_instances.items():
            if tensor_instance.tensor_meta.dynamic_group_name is not None:
                self.instance_object_manager.dynamic_group_instances[
                    (tensor_instance.tensor_meta.dynamic_group_name, mbs_id)
                ].append(tensor_instance)
        self.dynamic_shape_manager = DynamicShapeManager(
            self.instance_object_manager.dynamic_group_instances,
            gloo_pp_group=pp_gloo_group,
            pp_rank=pp_rank,
            ordered_groups=shape_broadcast_order,
        )
        for tensor_instance in self.instance_object_manager.tensor_instances.values():
            tensor_instance.dynamic_shape_manager = self.dynamic_shape_manager

    def instantiate_cpu_objects(self, parallel_dims: ParallelDims | None) -> None:
        for mbs_id in range(self.n_microbatches):
            for _, cpu_object_meta in self.meta_object_info.cpu_object_meta_items():
                self.instance_object_manager.create_cpu_object_instance_from_meta(
                    cpu_object_meta, mbs_id, parallel_dims
                )

    def instantiate_modules(self) -> None:
        for _, module_meta in self.meta_object_info.module_meta_items():
            if module_meta.id not in self.local_module_ids:
                continue
            self.instance_object_manager.create_module_instance_from_meta(module_meta)

    def _get_model_stage_init_args(
        self, task: ModelStageTask, stream_manager: StreamManager
    ) -> tuple[
        StageMeta,
        str,
        StageType,
        int,
        MetaSources,
        MetaSources,
        CollectionMeta,
        CollectionMeta,
        Callable[..., Any] | None,
        tuple[torch.cuda.Stream, ...],
    ]:
        stage_id = task.stage_id
        stage_type = task.type
        metadata_type = (
            StageType.FORWARD if stage_type == StageType.FORWARD_NO_GRAD else stage_type
        )
        if not self.meta_object_info.id_in_stages_meta(stage_id, metadata_type):
            raise TypeError(f"task stage not found in meta info {task}")
        stage_meta = self.meta_object_info.get_stage_meta(stage_id, metadata_type)
        if stage_type == StageType.FORWARD_NO_GRAD:
            for input_meta in stage_meta.get_input_tensors_meta(SourceType.FWD_OUTPUT):
                input_meta.add_consumer_stage((stage_id, stage_type))
        return (
            stage_meta,
            stage_id,
            stage_type,
            task.micro_batch_idx,
            {
                source: list(values)
                for source, values in stage_meta.inputs_meta_dict.items()
            },
            {
                source: list(values)
                for source, values in stage_meta.outputs_meta_dict.items()
            },
            stage_meta.args_meta,
            stage_meta.kwargs_meta,
            stage_meta.fn,
            stream_manager.get_streams(stage_meta.physical_resources),
        )

    def _resolve_p2p_tensor_dicts(
        self, task: P2PTask
    ) -> tuple[MetaSources, MetaSources]:
        """Resolve send_tensors/recv_tensors to input/output meta dicts."""
        inputs_dict: MetaSources = {}
        outputs_dict: MetaSources = {}

        if task.send_tensors:
            send_metas = []
            for tensor_id, _ in task.send_tensors:
                assert self.meta_object_info.id_in_tensors_meta(tensor_id), (
                    f"P2P SEND tensor_id {tensor_id} not in meta store"
                )
                send_metas.append(self.meta_object_info.get_tensor_meta(tensor_id))
            if send_metas:
                source = send_metas[0].source
                assert source is not None
                inputs_dict[source] = list(send_metas)

        if task.recv_tensors:
            recv_metas = []
            for tensor_id, _ in task.recv_tensors:
                assert self.meta_object_info.id_in_tensors_meta(tensor_id), (
                    f"P2P RECV tensor_id {tensor_id} not in meta store"
                )
                recv_metas.append(self.meta_object_info.get_tensor_meta(tensor_id))
            if recv_metas:
                source = recv_metas[0].source
                assert source is not None
                outputs_dict[source] = list(recv_metas)

        return inputs_dict, outputs_dict

    def _select_directional_p2p_group(
        self,
        task: P2PTask,
        inputs_dict: MetaSources,
        outputs_dict: MetaSources,
        p2p_direction_groups: dict[SourceType, dist.ProcessGroup] | None,
    ) -> dist.ProcessGroup:
        assert p2p_direction_groups is not None
        sources = set(inputs_dict) | set(outputs_dict)
        supported = {SourceType.FWD_OUTPUT, SourceType.BWD_OUTPUT}
        if len(sources) != 1 or not sources <= supported:
            tensor_ids = [
                tensor_id for tensor_id, _ in (*task.send_tensors, *task.recv_tensors)
            ]
            raise ValueError(
                f"Cannot select directional P2P group for {task.type.name} "
                f"{task.local_rank}->{task.peer_rank}: sources={sources}, "
                f"tensor_ids={tensor_ids}"
            )
        source = next(iter(sources))
        try:
            return p2p_direction_groups[source]
        except KeyError as error:
            raise ValueError(
                f"Directional P2P group for source {source.name} was not created"
            ) from error

    def _resolve_fsdp_tensor_dicts(
        self, task: FSDPTask
    ) -> tuple[MetaSources, MetaSources]:
        """Resolve FSDPTask.tensor_ids to input/output meta dicts."""
        metas = []
        for tensor_id, _ in task.tensor_ids:
            assert self.meta_object_info.id_in_tensors_meta(tensor_id), (
                f"FSDP tensor_id {tensor_id} not in meta store"
            )
            metas.append(self.meta_object_info.get_tensor_meta(tensor_id))
        if not metas:
            return {}, {}
        source = metas[0].source
        assert source is not None
        tensor_dict: MetaSources = {source: list(metas)}
        # FSDP stages have identical inputs and outputs
        return tensor_dict, tensor_dict

    def instantiate_stages(  # noqa: PLR0912, PLR0915
        self,
        stream_manager: StreamManager,
        yccl_manager: YCCLManager | None = None,
        fsdp_providers: dict[str, PPFSDPOpProvider] | None = None,
        fsdp_groups: dict[str, list[str]] | None = None,
        pp_group: dist.ProcessGroup | None = None,
        pp_gloo_group: dist.ProcessGroup | None = None,
        p2p_pair_groups: dict[int, tuple[dist.ProcessGroup, int]] | None = None,
        p2p_direction_groups: dict[SourceType, dist.ProcessGroup] | None = None,
        pp_mesh: DeviceMesh | None = None,
    ) -> None:
        if fsdp_providers is None:
            fsdp_providers = {}
        if fsdp_groups is None:
            fsdp_groups = {}
        self.schedule_stage_list = []
        for task in self.schedule:
            stage: StageInstance
            if isinstance(task, DropTensorTask):
                self.schedule_stage_list.append(None)
                continue
            elif isinstance(task, OptimizerStepTask):
                stage = self.instance_object_manager.create_optimizer_stage_instance(
                    pp_mesh=pp_mesh,
                    streams=stream_manager.get_streams(
                        (
                            "GPU",
                            *(
                                provider.physical_resources[0]
                                for provider in fsdp_providers.values()
                            ),
                        )
                    ),
                )
            elif isinstance(task, ModelStageTask):
                init_args = self._get_model_stage_init_args(task, stream_manager)
                stage = self.instance_object_manager.create_stage_instance(*init_args)
            elif isinstance(task, P2PTask):
                inputs_dict, outputs_dict = self._resolve_p2p_tensor_dicts(task)
                ids_inputs = ""
                for input_list in inputs_dict.values():
                    for input in input_list:
                        ids_inputs += f"{input.id}_"
                ids_outputs = ""
                for output_list in outputs_dict.values():
                    for output in output_list:
                        ids_outputs += f"{output.id}_"
                p2p_module_id = f"__p2p_{task.local_rank}_{task.peer_rank}_{ids_inputs}{ids_outputs}"
                yccl_send = None
                yccl_recv = None
                meta_group = pp_gloo_group
                payload_group = pp_group
                payload_peer_rank = task.peer_rank
                if task.type == StageType.YCCL_SEND and yccl_manager is not None:
                    yccl_send = yccl_manager.get_send(task.peer_rank)
                elif task.type == StageType.YCCL_RECV and yccl_manager is not None:
                    yccl_recv = yccl_manager.get_recv(task.peer_rank)
                elif task.type in (StageType.SEND, StageType.RECV):
                    if p2p_direction_groups:
                        payload_group = self._select_directional_p2p_group(
                            task,
                            inputs_dict,
                            outputs_dict,
                            p2p_direction_groups,
                        )
                        payload_peer_rank = task.peer_rank
                    else:
                        assert p2p_pair_groups is not None
                        pair_group, payload_peer_rank = p2p_pair_groups[task.peer_rank]
                        payload_group = pair_group
                stream_resource = {
                    StageType.YCCL_SEND: "InfiniBandOut",
                    StageType.YCCL_RECV: "InfiniBandIn",
                    StageType.SEND: "InfiniBandOut",
                    StageType.RECV: "InfiniBandIn",
                }[task.type]
                stage = self.instance_object_manager.create_p2p_stage_instance(
                    module_id=p2p_module_id,
                    type=task.type,
                    mbs_id=task.micro_batch_idx,
                    inputs_meta_dict=inputs_dict,
                    outputs_meta_dict=outputs_dict,
                    fn=None,
                    stream=stream_manager.get_streams(stream_resource),
                    peer_rank=(
                        payload_peer_rank
                        if task.type in (StageType.SEND, StageType.RECV)
                        else task.peer_rank
                    ),
                    group=payload_group,
                    meta_group=meta_group,
                    yccl_send=yccl_send,
                    yccl_recv=yccl_recv,
                )
            elif isinstance(task, FSDPTask):
                inputs_dict, outputs_dict = self._resolve_fsdp_tensor_dicts(task)
                module_ids = fsdp_groups.get(task.fsdp_group_id, [])
                module_instances = [
                    self.instance_object_manager.module_instances[module_id]
                    for module_id in module_ids
                ]
                fsdp_module_id = f"__fsdp_{task.fsdp_group_id}"
                fsdp_provider = fsdp_providers.get(task.fsdp_group_id)
                fsdp_bindings = self._get_fsdp_bindings(
                    task.fsdp_group_id, fsdp_provider, module_instances
                )
                stream = stream_manager.get_streams(
                    fsdp_provider.physical_resources
                    if fsdp_provider is not None
                    and task.type in (StageType.UNSHARD, StageType.REDUCE)
                    else "GPU"
                )
                stage = self.instance_object_manager.create_fsdp_stage_instance(
                    module_id=fsdp_module_id,
                    type=task.type,
                    mbs_id=0,
                    inputs_meta_dict=inputs_dict,
                    outputs_meta_dict=outputs_dict,
                    module_instances=module_instances,
                    stream=stream,
                    fsdp_provider=fsdp_provider,
                    fsdp_bindings=fsdp_bindings,
                )
            else:
                raise TypeError(f"Unsupported schedule task: {task!r}")
            self.schedule_stage_list.append(stage)

    def validate_stages(self) -> None:
        """Validate FWD/BWD param consistency for every model stage instance.

        ``stage_instances`` is keyed by ``(stage_id, StageType, mbs)`` so we
        iterate FORWARD entries and look up the BACKWARD by the same
        ``stage_id``. ``stage_meta.module_id`` connects each stage back to
        the module instance whose parameters it touches.
        """
        stage_instances = self.instance_object_manager.stage_instances
        module_instances = self.instance_object_manager.module_instances
        for (stage_id, stage_type, mbs_id), fwd_stage in stage_instances.items():
            if stage_type != StageType.FORWARD:
                continue
            bwd_key = (stage_id, StageType.BACKWARD, mbs_id)
            if bwd_key not in stage_instances:
                continue
            assert isinstance(fwd_stage, _ModelStageInstanceBase)
            module_id = fwd_stage.stage_meta.module_id
            module_instance = module_instances.get(module_id)
            if module_instance is None:
                continue
            params = module_instance.param_instances
            fwd_params = fwd_stage.input_dict[SourceType.PARAM]
            bwd_stage = stage_instances[bwd_key]
            assert isinstance(bwd_stage, _ModelStageInstanceBase)
            bwd_params = bwd_stage.input_dict[SourceType.PARAM]
            grads = bwd_stage.output_dict[SourceType.GRAD]
            for param, fwd_param, bwd_param in zip(
                params, fwd_params, bwd_params, strict=True
            ):
                assert fwd_param == bwd_param
                assert fwd_param == param
            param_grads = [param.grad for param in params]
            for grad in grads:
                assert grad in param_grads

    def set_debug_mode(self, debug_mode: bool) -> None:
        for tensor_instance in self.instance_object_manager.tensor_instances.values():
            tensor_instance.debug_mode = debug_mode
            tensor_instance.readiness_tracker.debug_mode = debug_mode
            tensor_instance.storage_instance.usage_tracker.debug_mode = debug_mode

    def instantiate(
        self,
        stream_manager: StreamManager,
        yccl_manager: YCCLManager | None = None,
        fsdp_providers: dict[str, PPFSDPOpProvider] | None = None,
        fsdp_groups: dict[str, list[str]] | None = None,
        pp_group: dist.ProcessGroup | None = None,
        parallel_dims: ParallelDims | None = None,
        debug_mode: bool = False,
        pp_gloo_group: dist.ProcessGroup | None = None,
        p2p_pair_groups: dict[int, tuple[dist.ProcessGroup, int]] | None = None,
        p2p_direction_groups: dict[SourceType, dist.ProcessGroup] | None = None,
        pp_rank: int = 0,
        shape_broadcast_order: list[DynamicShapeRoute] | None = None,
    ) -> tuple[PPInstanceObjectsInfo, DynamicShapeManager]:
        self.instantiate_modules()
        self.instantiate_tensors(
            pp_gloo_group=pp_gloo_group,
            pp_rank=pp_rank,
            shape_broadcast_order=shape_broadcast_order,
        )
        self.set_debug_mode(debug_mode)
        self.instantiate_cpu_objects(parallel_dims)
        self.instantiate_stages(
            stream_manager,
            yccl_manager,
            fsdp_providers,
            fsdp_groups,
            pp_group,
            pp_gloo_group=pp_gloo_group,
            p2p_pair_groups=p2p_pair_groups,
            p2p_direction_groups=p2p_direction_groups,
            pp_mesh=parallel_dims.meshes.get("pp")
            if parallel_dims is not None
            else None,
        )
        return (
            self.instance_object_manager.get_instance_objects_info(),
            self.dynamic_shape_manager,
        )

    def get_instance_objects_info(self) -> PPInstanceObjectsInfo:
        return self.instance_object_manager.get_instance_objects_info()
