"""Builder for ScheduleRunner: links pre-materialised modules and assembles the runner."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    RECV_STAGES,
    SEND_STAGES,
    SourceType,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import ModuleMeta
from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.task_types import (
    ModelStageTask,
    P2PTask,
    ScheduleTask,
)
from ydt_core.experimental.distributed.pipeline_parallel.tensor_ops import (
    TensorOperations,
    TensorOperationsBuilder,
)

from .context import StageContext
from .nccl import p2p_nccl_options
from .schedule_runner import ScheduleRunner, get_rank
from .shape_manager import DynamicShapeRoute
from .stage_instantiation_handler import (
    StageInstantiationHandler,
)
from .yccl_manager import YCCLManager

_PP_DIRECTION_GROUP_CACHE: WeakKeyDictionary[
    dist.ProcessGroup, dict[int | None, dict[SourceType, dist.ProcessGroup]]
] = WeakKeyDictionary()

if TYPE_CHECKING:
    from ydt_core.distributed.parallel_dims import ParallelDims
    from ydt_core.experimental.distributed.pipeline_parallel.fsdp import (
        PPFSDPOpProvider,
    )
    from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta_object_manager import (
        PPMetaObjectsInfo,
    )
    from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders import (
        PPRankPlan,
    )

    from .instance_object_manager import PPInstanceObjectsInfo
    from .stream_manager import StreamManager


class PPScheduleRunnerBuilder:
    """Builds a ScheduleRunner from meta info, pre-materialised modules and a schedule.

    Module materialisation (instantiation, state_dict, device move, EP, etc.)
    is the responsibility of ``PPModel``.  This builder only:

    * creates tensor / stage instances from meta,
    * links the already-materialised modules into their instances,
    * creates FSDP2OpProvider for PP-specific FSDP,
    * warms up buffers, and
    * assembles the final ``ScheduleRunner``.
    """

    def __init__(
        self,
        meta_object_info: PPMetaObjectsInfo,
        parallel_dims: ParallelDims | None,
        *,
        tensor_operations: TensorOperations | None = None,
    ) -> None:
        self.tensor_operations = (
            tensor_operations
            if tensor_operations is not None
            else TensorOperationsBuilder().build()
        )
        self.meta_object_info = meta_object_info
        self.parallel_dims = parallel_dims
        (
            self.pp_group,
            self.pp_yccl_inter_color,
            self.pp_yccl_intra_color,
        ) = self._extract_pp_group_and_yccl_colors(parallel_dims)
        # Dedicated gloo group over this rank's PP ranks, used only for the
        # CPU shape/metadata send-recv in P2P stages (the payload still goes
        # over the NCCL pp_group). It is created with
        # use_local_synchronization=True so only the (disjoint) PP members
        # rendezvous, avoiding the world-wide new_group coordination that
        # deadlocks when disjoint subgroups are created in one collective slot.
        self.pp_gloo_group = self._create_pp_gloo_group(self.pp_group)

    def _build_shape_broadcast_order(
        self, rank_plans: list[PPRankPlan]
    ) -> list[DynamicShapeRoute]:
        """Build exact dynamic-shape routes in a canonical order."""
        if self.pp_group is None:
            return []
        candidates = self._find_dynamic_shape_producers(rank_plans)
        consumers, consumer_ndims = self._find_dynamic_shape_consumers(rank_plans)
        routes = self._build_dynamic_shape_routes(candidates, consumers, consumer_ndims)
        route_by_key = {route.key: route for route in routes}
        return [
            route_by_key[key]
            for key, _ in sorted(candidates.items(), key=lambda item: item[1][0])
            if key in route_by_key
        ]

    def _find_dynamic_shape_producers(
        self, rank_plans: list[PPRankPlan]
    ) -> dict[tuple[str, int], tuple[int, int, int]]:
        candidates: dict[tuple[str, int], tuple[int, int, int]] = {}
        for rank, rank_plan in enumerate(rank_plans):
            for task in rank_plan.steps:
                if (
                    not isinstance(task, ModelStageTask)
                    or task.type != StageType.FORWARD
                ):
                    continue
                if not self.meta_object_info.id_in_stages_meta(
                    task.stage_id, StageType.FORWARD
                ):
                    continue
                meta = self.meta_object_info.get_stage_meta(
                    task.stage_id, StageType.FORWARD
                )
                if SourceType.FWD_OUTPUT not in meta.outputs_meta_dict:
                    continue
                for tm in meta.get_output_tensors_meta(SourceType.FWD_OUTPUT):
                    if tm.dynamic_group_name is None:
                        continue
                    key = (tm.dynamic_group_name, task.micro_batch_idx)
                    candidate = (int(task.stage_id), len(tm.shape), rank)
                    if key not in candidates or candidate[0] < candidates[key][0]:
                        candidates[key] = candidate
        return candidates

    def _find_dynamic_shape_consumers(
        self, rank_plans: list[PPRankPlan]
    ) -> tuple[
        dict[tuple[str, int], set[int]],
        dict[tuple[str, int], set[int]],
    ]:
        consumers: dict[tuple[str, int], set[int]] = {}
        consumer_ndims: dict[tuple[str, int], set[int]] = {}
        for rank, rank_plan in enumerate(rank_plans):
            known: set[tuple[str, int]] = set()
            for task in rank_plan.steps:
                if self._record_locally_produced_shapes(task, known):
                    continue
                p2p_tensors = self._get_p2p_shape_tensors(task)
                if p2p_tensors is None:
                    continue
                tensor_refs, is_receive = p2p_tensors
                for tensor_id, micro_batch_idx in tensor_refs:
                    tensor_meta = self.meta_object_info.get_tensor_meta(tensor_id)
                    if tensor_meta.dynamic_group_name is None:
                        continue
                    key = (tensor_meta.dynamic_group_name, micro_batch_idx)
                    if is_receive and key not in known:
                        consumers.setdefault(key, set()).add(rank)
                        consumer_ndims.setdefault(key, set()).add(
                            len(tensor_meta.shape)
                        )
                    known.add(key)
        return consumers, consumer_ndims

    def _record_locally_produced_shapes(
        self,
        task: ScheduleTask,
        known: set[tuple[str, int]],
    ) -> bool:
        if not isinstance(task, ModelStageTask):
            return False
        if task.type not in (StageType.FORWARD, StageType.FORWARD_NO_GRAD):
            return True
        stage_type = (
            StageType.FORWARD if task.type == StageType.FORWARD_NO_GRAD else task.type
        )
        if not self.meta_object_info.id_in_stages_meta(task.stage_id, stage_type):
            return True
        meta = self.meta_object_info.get_stage_meta(task.stage_id, stage_type)
        if SourceType.FWD_OUTPUT not in meta.outputs_meta_dict:
            return True
        for tensor_meta in meta.get_output_tensors_meta(SourceType.FWD_OUTPUT):
            if tensor_meta.dynamic_group_name is not None:
                known.add((tensor_meta.dynamic_group_name, task.micro_batch_idx))
        return True

    @staticmethod
    def _get_p2p_shape_tensors(
        task: ScheduleTask,
    ) -> tuple[list[tuple[int, int]], bool] | None:
        if not isinstance(task, P2PTask):
            return None
        if task.type in SEND_STAGES:
            return task.send_tensors, False
        if task.type in RECV_STAGES:
            return task.recv_tensors, True
        return None

    @staticmethod
    def _build_dynamic_shape_routes(
        candidates: dict[tuple[str, int], tuple[int, int, int]],
        consumers: dict[tuple[str, int], set[int]],
        consumer_ndims: dict[tuple[str, int], set[int]],
    ) -> list[DynamicShapeRoute]:
        routes = []
        for key, ranks in consumers.items():
            if key not in candidates:
                raise ValueError(
                    f"Dynamic-shape consumer {key!r} has no forward producer"
                )
            _, ndim, producer = candidates[key]
            if consumer_ndims[key] != {ndim}:
                raise ValueError(
                    f"Dynamic-shape route {key!r} has producer ndim={ndim} "
                    f"and consumer ndims={sorted(consumer_ndims[key])}"
                )
            if producer in ranks:
                raise ValueError(
                    f"Dynamic-shape producer rank {producer} needs {key!r} "
                    "before producing it"
                )
            routes.append(
                DynamicShapeRoute(
                    key=key,
                    ndim=ndim,
                    producer=producer,
                    consumers=tuple(sorted(ranks)),
                )
            )
        return routes

    def _create_pp_gloo_group(
        self,
        pp_group: dist.ProcessGroup | None,
    ) -> dist.ProcessGroup | None:
        """Create a gloo (CPU) group mirroring the PP group's ranks."""
        if pp_group is None:
            return None
        pp_ranks = dist.get_process_group_ranks(pp_group)
        group = dist.new_group(
            ranks=pp_ranks,
            backend="gloo",
            use_local_synchronization=True,
        )
        if group is None:
            raise RuntimeError("The PP rank is not a member of its metadata group")
        return cast("dist.ProcessGroup", group)

    def _create_pp_pair_groups(
        self,
        pp_group: dist.ProcessGroup | None,
        peer_ranks: set[int],
        max_ctas: int | None = None,
    ) -> dict[int, tuple[dist.ProcessGroup, int]]:
        """Create independent NCCL communicators for scheduled PP edges."""
        if pp_group is None:
            return {}
        pp_ranks = dist.get_process_group_ranks(pp_group)
        global_rank = dist.get_rank()
        groups = {}
        local_pairs = [
            tuple(sorted((global_rank, dist.get_global_rank(pp_group, peer_rank))))
            for peer_rank in peer_ranks
        ]
        all_pairs: list[list[tuple[int, ...]] | None] = [None] * dist.get_world_size()
        dist.all_gather_object(all_pairs, local_pairs)
        for pair_tuple in sorted(
            {pair for pairs in all_pairs if pairs is not None for pair in pairs}
        ):
            pair = list(pair_tuple)
            group = dist.new_group(ranks=pair, pg_options=p2p_nccl_options(max_ctas))
            if global_rank not in pair:
                continue
            peer_global_rank = pair[1] if global_rank == pair[0] else pair[0]
            if peer_global_rank not in pp_ranks:
                continue
            peer_pp_rank = dist.get_group_rank(pp_group, peer_global_rank)
            assert isinstance(group, dist.ProcessGroup)
            peer_pair_rank = dist.get_group_rank(group, peer_global_rank)
            if peer_pair_rank == dist.get_rank(group):
                raise RuntimeError(
                    f"PP pair group mapped peer {peer_global_rank} to self"
                )
            groups[peer_pp_rank] = (
                group,
                peer_pair_rank,
            )
        return groups

    def _create_pp_direction_groups(
        self,
        pp_group: dist.ProcessGroup | None,
        max_ctas: int | None = None,
    ) -> dict[SourceType, dist.ProcessGroup]:
        """Create full-PP NCCL communicators for forward and backward traffic."""
        if pp_group is None:
            return {}
        by_limit = _PP_DIRECTION_GROUP_CACHE.setdefault(pp_group, {})
        cached = by_limit.get(max_ctas)
        if cached is not None:
            return cached
        split_ranks = [list(range(dist.get_world_size(pp_group)))]
        downstream = dist.split_group(
            parent_pg=pp_group,
            split_ranks=split_ranks,
            pg_options=p2p_nccl_options(max_ctas),
            group_desc="ydt_pp_p2p_downstream",
        )
        upstream = dist.split_group(
            parent_pg=pp_group,
            split_ranks=split_ranks,
            pg_options=p2p_nccl_options(max_ctas),
            group_desc="ydt_pp_p2p_upstream",
        )
        if downstream is None or upstream is None:
            raise RuntimeError(
                "A PP rank was unexpectedly excluded from a directional P2P group"
            )
        groups = {
            SourceType.FWD_OUTPUT: downstream,
            SourceType.BWD_OUTPUT: upstream,
        }
        by_limit[max_ctas] = groups
        return groups

    def _extract_pp_group_and_yccl_colors(
        self,
        parallel_dims: ParallelDims | None,
    ) -> tuple[dist.ProcessGroup | None, int, int]:
        """Use PP ranks as MuonAllToAll inter-communicator ranks."""
        if parallel_dims is None:
            return None, 0, 0

        pp_mesh = parallel_dims.meshes.get("pp") if parallel_dims.pp_enabled else None
        if pp_mesh is None:
            return None, 0, 0
        pp_group = pp_mesh.get_group()
        if pp_group is None:
            return None, 0, 0
        return (
            pp_group,
            0,
            pp_mesh.get_local_rank(),
        )

    def _set_model_context(
        self,
        task: ModelStageTask,
        context: StageContext,
        instance_objects_info: PPInstanceObjectsInfo,
        fsdp_providers: dict[str, PPFSDPOpProvider],
    ) -> None:
        """Set context for model computation stages.

        ``task.stage_id`` keys the context, but the owning module instance
        is identified by ``stage_meta.module_id``: one module instance can
        back multiple call sites, so we look it up via the FORWARD stage
        meta for this ``stage_id``.
        """
        stage_type = task.type
        context.works = []
        if stage_type in (StageType.FORWARD, StageType.FORWARD_NO_GRAD):
            stage_meta = self.meta_object_info.get_stage_meta(
                task.stage_id, StageType.FORWARD
            )
            module_id = stage_meta.module_id
            context.module = instance_objects_info.get_module_instance(
                module_id
            ).retrieve()
            context.fsdp_provider = fsdp_providers.get(module_id, None)
            leaves = (
                *stage_meta.args_meta.iter_leaves(),
                *stage_meta.kwargs_meta.iter_leaves(),
            )
            aux: list[torch.nn.Module] = []
            seen: set[str] = {module_id}
            for leaf in leaves:
                if isinstance(leaf, ModuleMeta) and leaf.id not in seen:
                    seen.add(leaf.id)
                    aux.append(
                        instance_objects_info.get_module_instance(leaf.id).retrieve()
                    )
            context.aux_modules = aux

    def create_contexts(
        self,
        schedule: list[ScheduleTask],
        instance_objects_info: PPInstanceObjectsInfo,
        fsdp_providers: dict[str, PPFSDPOpProvider],
    ) -> dict[tuple[str, int], StageContext]:
        """Create StageContexts for model stages only. P2P/FSDP need no context."""
        stage_contexts = {}
        for task in schedule:
            if not isinstance(task, ModelStageTask):
                continue
            key = (task.stage_id, task.micro_batch_idx)
            if key not in stage_contexts:
                stage_contexts[key] = StageContext(task.stage_id, task.micro_batch_idx)
            self._set_model_context(
                task, stage_contexts[key], instance_objects_info, fsdp_providers
            )
        return stage_contexts

    def warm_up_buffers(
        self,
        instance_objects_info: PPInstanceObjectsInfo,
        device: torch.device,
        seq_len: int,
    ) -> None:
        for _, module_instance in instance_objects_info.module_instances_items():
            module = module_instance.retrieve()
            warm_up = getattr(module, "warm_up_buffers", None)
            if callable(warm_up):
                with torch.device(device):
                    warm_up(max_position_idx=seq_len)

    def _get_max_p2p_buffer_size_bytes(self, rank_schedule: list[ScheduleTask]) -> int:
        """Compute the max tensor size in bytes across all P2P (YCCL_SEND/YCCL_RECV) stages."""
        yccl_types = {StageType.YCCL_SEND, StageType.YCCL_RECV}
        min_yccl_buffer_size = 4 * 16384 * 4096
        max_size = 0
        yccl_enabled = False
        for step in rank_schedule:
            if not isinstance(step, P2PTask) or step.type not in yccl_types:
                continue
            yccl_enabled = True
            for tensor_id, _ in step.send_tensors + step.recv_tensors:
                tensor_meta = self.meta_object_info.get_tensor_meta(tensor_id)
                size = max(
                    min_yccl_buffer_size,
                    4 * tensor_meta.numel * tensor_meta.dtype.itemsize,
                )
                max_size = max(max_size, size)
        return max_size if yccl_enabled else 0

    def _validate_world_providers(
        self, rank_plan: PPRankPlan, providers: dict[str, PPFSDPOpProvider]
    ) -> None:
        if rank_plan.fsdp is None:
            return
        world_groups = [
            key for key, group in rank_plan.fsdp.groups.items() if group.mesh == "world"
        ]
        if not world_groups:
            return
        parameter_ids = rank_plan.fsdp_group_param_ids()
        assert parameter_ids is not None
        for group_id in world_groups:
            provider = providers.get(group_id)
            if (
                provider is None
                or self.parallel_dims is None
                or provider.mesh != self.parallel_dims.world_mesh
            ):
                raise ValueError(
                    f"World FSDP group {group_id!r} requires an FSDP provider "
                    "on the full world mesh. Check parallelism.fsdp."
                )
            if provider.parameter_ids != tuple(parameter_ids[group_id]):
                raise ValueError(
                    f"World FSDP group {group_id!r} provider parameter IDs "
                    "do not match the scheduled order"
                )

    def build(
        self,
        rank_plan: PPRankPlan,
        device: torch.device,
        *,
        pp_rank: int,
        loss_rank: int,
        n_microbatches: int,
        enable_free_events: bool,
        shape_broadcast_order: list[DynamicShapeRoute],
        modules: dict[str, torch.nn.Module],
        stream_manager: StreamManager,
        fsdp_providers: dict[str, PPFSDPOpProvider] | None = None,
        debug_mode: bool = False,
        p2p_process_group_strategy: str = "pairwise",
        p2p_nccl_max_ctas: int | None = None,
    ) -> ScheduleRunner:
        """Link pre-materialised modules, create stages, assemble ScheduleRunner."""
        if fsdp_providers is None:
            fsdp_providers = {}
        self._validate_world_providers(rank_plan, fsdp_providers)
        actual_rank = get_rank(self.pp_group)
        if actual_rank != pp_rank:
            raise ValueError(
                f"Selected PP rank plan {pp_rank} does not match process-group "
                f"rank {actual_rank}"
            )
        rank_schedule = rank_plan.steps
        local_module_ids = rank_plan.local_module_ids_set()
        fsdp_groups = (
            rank_plan.fsdp.module_groups() if rank_plan.fsdp is not None else None
        )
        buffer_size_bytes = self._get_max_p2p_buffer_size_bytes(rank_schedule)
        p2p_direction_groups: dict[SourceType, dist.ProcessGroup]
        if self.pp_group is not None and buffer_size_bytes > 0:
            yccl_manager = YCCLManager(
                buffer_size_bytes,
                self.pp_group,
                inter_color=self.pp_yccl_inter_color,
                intra_color=self.pp_yccl_intra_color,
                # All P2P tasks use one stream per direction, permitting peer reuse.
                share_yccl_p2p_buffers=True,
            )
            p2p_pair_groups = {}
            p2p_direction_groups = {}
        else:
            yccl_manager = None
            if p2p_process_group_strategy == "pairwise":
                peer_ranks = {
                    task.peer_rank
                    for task in rank_schedule
                    if isinstance(task, P2PTask)
                    and task.type in (StageType.SEND, StageType.RECV)
                }
                p2p_pair_groups = self._create_pp_pair_groups(
                    self.pp_group, peer_ranks, p2p_nccl_max_ctas
                )
                p2p_direction_groups = {}
            elif p2p_process_group_strategy == "directional":
                p2p_pair_groups = {}
                p2p_direction_groups = self._create_pp_direction_groups(
                    self.pp_group, p2p_nccl_max_ctas
                )
            else:
                raise ValueError(
                    "Unknown P2P process-group strategy: "
                    f"{p2p_process_group_strategy!r}"
                )

        handler = StageInstantiationHandler(
            self.meta_object_info,
            rank_schedule,
            local_module_ids,
            n_microbatches,
            tensor_operations=self.tensor_operations,
        )

        # 1. Create stages (providers and pp_group are available)
        instance_objects_info, dynamic_shape_manager = handler.instantiate(
            stream_manager,
            yccl_manager,
            fsdp_providers,
            fsdp_groups,
            self.pp_group,
            self.parallel_dims,
            debug_mode,
            pp_gloo_group=self.pp_gloo_group,
            p2p_pair_groups=p2p_pair_groups,
            p2p_direction_groups=p2p_direction_groups,
            pp_rank=pp_rank,
            shape_broadcast_order=shape_broadcast_order,
        )

        # 2. Link pre-materialised modules to their instances (in PP meta-run)
        self._link_modules(instance_objects_info, modules)
        handler.initialize_fsdp_bindings()

        if enable_free_events:
            for stage in instance_objects_info.stage_instances.values():
                stage.enable_auto_free = False

        # 4. Create contexts (model stages only)
        stage_contexts = self.create_contexts(
            rank_schedule, instance_objects_info, fsdp_providers
        )

        return ScheduleRunner(
            stage_contexts=stage_contexts,
            instance_objects_info=instance_objects_info,
            stream_manager=stream_manager,
            dynamic_shape_manager=dynamic_shape_manager,
            fsdp_providers=fsdp_providers,
            schedule=rank_schedule,
            schedule_stage_list=handler.schedule_stage_list,
            n_microbatches=n_microbatches,
            device=device,
            group=self.pp_group,
            loss_tensor_id=self.meta_object_info.get_loss_tensor_meta().id,
            loss_rank=loss_rank,
            debug_mode=debug_mode,
        )

    def _link_modules(
        self,
        instance_objects_info: PPInstanceObjectsInfo,
        modules: dict[str, torch.nn.Module],
    ) -> None:
        """Link pre-materialised modules to their instances."""
        for module_id, module in modules.items():
            module_instance = instance_objects_info.get_module_instance(module_id)
            if module_instance.module is None:
                module_instance.store(module)
