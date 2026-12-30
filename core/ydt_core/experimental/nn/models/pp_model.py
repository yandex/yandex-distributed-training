# mypy: ignore-errors
"""PPModel: pure module container for pipeline-parallel modules."""

from __future__ import annotations

import operator
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Self

import attrs
import torch
import torch.nn as nn

from ydt_core.adapters import ModuleWithCanonicalStateDictAdapter
from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.data.batch import Batch
from ydt_core.distributed.activation_checkpointing import unwrap_module
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.distributed.expert_parallel import EPConfig, EPModule, shard_experts
from ydt_core.distributed.fake_fsdp import FakeFSDPConfig
from ydt_core.distributed.fsdp import (
    DPCPModule,
    FSDP2Config,
    FSDPConfig,
    FSDPModuleBase,
    build_yccl_handle,
)
from ydt_core.experimental.distributed.pipeline_parallel.fsdp import (
    FakeFSDPOpProvider,
    FSDP2OpProvider,
    PPFSDPOpProvider,
    YaFSDPOpProvider,
)
from ydt_core.experimental.distributed.pipeline_parallel.fsdp.yafsdp import (
    init_shared_state,
)
from ydt_core.experimental.distributed.pipeline_parallel.resources import (
    fsdp_mesh_topology,
    mesh_topology,
)
from ydt_core.experimental.distributed.pipeline_parallel.schedule_runner.stream_manager import (
    StreamManager,
)
from ydt_core.fp8 import Float8Config, Float8Module
from ydt_core.logging.metrics.activations import ActivationStatsMixin
from ydt_core.nn.models._base import ModelBase
from ydt_core.nn.modules import ModuleBase
from ydt_core.nn.modules.moe.experts import FP8ForwardImpl, MoEMLP

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh
    from yccl import Handle

    from ydt_core.distributed.context_parallel import CPConfig
    from ydt_core.distributed.fsdp import YaFSDPConfig
    from ydt_core.distributed.parallel_dims import ParallelDims
    from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta_object_manager import (
        PPMetaObjectsInfo,
    )
    from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders import (
        PPRankPlan,
        RankFSDPPlan,
    )
    from ydt_core.logging.metrics.metric import ReduceOp, TransformOp
    from ydt_core.nn.modules import ModuleConfigBase


def load_state_dict_into_module(
    module: torch.nn.Module, local_state_dict: dict, prefix: str = ""
) -> None:
    """Recursively load state_dict into module and its children."""
    local_metadata: dict = {}
    module._load_from_state_dict(
        local_state_dict,
        prefix,
        local_metadata,
        True,
        [],
        [],
        [],
    )
    for name, child in module._modules.items():
        if child is not None:
            child_prefix = prefix + name + "."
            child_state_dict = {
                k: v for k, v in local_state_dict.items() if k.startswith(child_prefix)
            }
            load_state_dict_into_module(child, child_state_dict, child_prefix)


def _flatten_compile_config(
    config: CompileConfig, prefix: str = ""
) -> dict[str, CompileConfig]:
    """Flatten a nested compile config into ``{dotted.field.path: node}``.

    Recurses into every attrs field whose value is itself a ``CompileConfig``,
    using the field names as path segments (e.g.
    ``transformer.block.pre_attn_norm``). The root config is not included.
    """
    result: dict[str, CompileConfig] = {}
    if prefix:
        result[prefix] = config
    for field in attrs.fields(type(config)):
        value = getattr(config, field.name)
        if isinstance(value, CompileConfig):
            child = f"{prefix}.{field.name}" if prefix else field.name
            result.update(_flatten_compile_config(value, child))
    return result


def _normalize_module_prefix(prefix: str) -> str:
    """Map a flat-module FQN prefix onto the compile-config field namespace.

    - ``blocks.<int>`` (the transformer block ``ModuleDict``) -> ``block`` (the
      ``TransformerCompileConfig.block`` field that applies to every block).
    - ``transformer_layer`` (the MTP head's block) -> ``transformer.block`` so
      the head reuses the same ``transformer.block`` compile config as the base
      blocks, mirroring ``ModelWithMTP.apply_compile``.
    """
    parts = prefix.split(".")
    out: list[str] = []
    i = 0
    while i < len(parts):
        if parts[i] == "blocks" and i + 1 < len(parts) and parts[i + 1].isdigit():
            out.append("block")
            i += 2
        elif parts[i] == "transformer_layer":
            out.extend(("transformer", "block"))
            i += 1
        else:
            out.append(parts[i])
            i += 1
    return ".".join(out)


def _match_compile_config(
    normalized_prefix: str, flat: dict[str, CompileConfig]
) -> CompileConfig | None:
    """Return the most specific flat config path that is a suffix of the prefix.

    A config path matches a module when its segments are a tail of the module's
    normalized prefix (so wrapper roots like ``base.language_model`` are ignored
    and only the language-model structure is matched). The longest such path
    wins, so a sub-config (e.g. ``transformer.block.attention``) is preferred
    over its parent.
    """
    prefix_parts = normalized_prefix.split(".")
    best: CompileConfig | None = None
    best_len = 0
    for path, node in flat.items():
        path_parts = path.split(".")
        n = len(path_parts)
        if n <= len(prefix_parts) and prefix_parts[-n:] == path_parts and n > best_len:
            best, best_len = node, n
    return best


class PPModel(
    EPModule,
    Float8Module,
    FSDPModuleBase,
    CPModule,
    ModelBase[Batch, torch.Tensor, CompileConfig],
    ModuleWithCanonicalStateDictAdapter,
):
    """Pure module container for pipeline-parallel training.

    Handles only module-related concerns: materialisation from meta,
    state_dict loading, device placement, ``nn.ModuleDict`` registration,
    and optimisation hooks (``apply_ep``, ``named_parameters``).

    All scheduling, runner building, and execution logic lives outside
    this class (see ``pp/__init__.py`` helpers and the trainer).
    """

    def __init__(
        self,
        *,
        config: ModuleConfigBase[Any],
        meta_object_info: PPMetaObjectsInfo,
        rank_plan: PPRankPlan,
        device: torch.device | str,
        param_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(config=config)
        self._canonical_prefix = (
            "base." if hasattr(config, "base") and hasattr(config, "loss") else ""
        )
        self.rank_plan = rank_plan
        self.device = torch.device(device) if isinstance(device, str) else device
        self.stream_manager = StreamManager()
        self.fsdp_providers: dict[str, PPFSDPOpProvider] = {}

        self.pp_modules = nn.ModuleDict()
        self.module_prefixes: dict[str, str] = {}
        self._parameter_id_to_runtime: dict[int, tuple[str, str]] = {}
        self._parameter_object_id_to_metadata_id: dict[int, int] = {}
        for module_id in sorted(rank_plan.local_module_ids):
            module_meta = meta_object_info.get_module_meta(module_id)
            module = module_meta.instantiate()
            self.pp_modules[module_id] = module
            self.module_prefixes[module_id] = module_meta.prefix
            parameter_metas = list(module_meta.parameters_meta())
            named_parameters = list(module.named_parameters())
            if len(parameter_metas) != len(named_parameters):
                raise ValueError(
                    f"Parameter metadata/runtime mismatch for module {module_id!r}: "
                    f"{len(parameter_metas)} != {len(named_parameters)}"
                )
            for parameter_meta, (parameter_name, parameter) in zip(
                parameter_metas, named_parameters, strict=True
            ):
                self._parameter_id_to_runtime[parameter_meta.id] = (
                    module_id,
                    parameter_name,
                )
                self._parameter_object_id_to_metadata_id[id(parameter)] = (
                    parameter_meta.id
                )

        # Keep a flat lookup for internal use (module_id → module).
        self._pp_modules_flat: dict[str, nn.Module] = dict(self.pp_modules.items())

        # Build a virtual module tree that mirrors the original FQN hierarchy
        # so that PyTorch's native module traversal (named_children, state_dict,
        # _iterate_valid_model_state) produces correct FQNs.
        self._register_fqn_tree()
        # Check validity of PPModel according to config
        self.validate_pp_model(config)

    def to_empty(
        self, *, device: torch.device | str | int | None, recurse: bool = True
    ) -> Self:
        provider = next(iter(self.fsdp_providers.values()), None)
        if isinstance(provider, FakeFSDPOpProvider):
            provider.to_empty(self, device=device, recurse=recurse)
            return self
        return super().to_empty(device=device, recurse=recurse)

    def init_weights(self) -> None:
        super().init_weights()
        # to_empty() replaces the module-visible local shard storage after
        # YaFSDP providers are constructed. Make their internal padded shards
        # own the freshly initialized values before the first unshard.
        for provider in self.fsdp_providers.values():
            provider.reset_sharded_params()

    def _register_fqn_tree(self) -> None:
        """Register PP modules at their original FQN paths in the native module tree.

        For a module with prefix ``transformer.blocks.5``, this creates the
        intermediate containers (``self.transformer``, ``self.transformer.blocks``)
        and registers the module as child ``5``, so that PyTorch's native
        ``named_children()`` / ``state_dict()`` traversal produces correct FQNs.
        """
        # Remove the flat pp_modules dict from the native tree — we'll re-register
        # each module at its proper FQN path instead.
        del self.pp_modules
        pp_module_cls = type("PPModule", (ModuleBase, DPCPModule), {})

        for module_id, prefix in self.module_prefixes.items():
            module = self._pp_modules_flat[module_id]
            if not prefix:
                # Root-level module (rare) — register directly.
                continue
            parts = prefix.split(".")
            parent = self
            for part in parts[:-1]:
                if not hasattr(parent, part):
                    # Create a lightweight container for intermediate path segments.
                    parent.add_module(part, pp_module_cls())
                parent = getattr(parent, part)
            parent.add_module(parts[-1], module)

    def apply_ep(
        self,
        config: EPConfig,
        ep_mesh: DeviceMesh,
    ) -> None:
        super().apply_ep(config, ep_mesh)
        for module in self._pp_modules_flat.values():
            if isinstance(module, MoEMLP):
                module.apply_ep(config, ep_mesh)
                shard_experts(module, ep_mesh)

    def apply_dp_cp(
        self,
        dp_cp_mesh: DeviceMesh,
        comm_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        comm_group = (
            comm_group
            if comm_group is not None
            else torch.distributed.new_group(
                torch.distributed.get_process_group_ranks(dp_cp_mesh.get_group())
            )
        )
        for module in self._pp_modules_flat.values():
            if isinstance(module, DPCPModule):
                module.apply_dp_cp(dp_cp_mesh, comm_group)

    def warm_up_buffers(self, **kwargs) -> None:
        for module in self._pp_modules_flat.values():
            if hasattr(module, "warm_up_buffers"):
                module.warm_up_buffers(**kwargs)

    def apply_fsdp(self, config: FSDPConfig, parallel_dims: ParallelDims) -> None:
        if isinstance(config, FSDP2Config):
            self._apply_fsdp2(config, parallel_dims)
        else:
            self._apply_ya_fsdp(config, parallel_dims)

    def _fsdp_provider_kwargs(
        self, group_id: str, module_ids: list[str], parallel_dims: ParallelDims
    ) -> dict[str, Any]:
        params, modules, parameter_ids = self._resolve_fsdp_group(group_id, module_ids)
        world_sharded = self.rank_plan.fsdp.groups[group_id].mesh == "world"
        expert_owners = [
            isinstance(module, MoEMLP) and parallel_dims.ep_enabled
            for module in modules
        ]
        expert = any(expert_owners)
        if expert and not all(expert_owners):
            raise ValueError("An FSDP group cannot mix dense and expert mesh ownership")
        if expert and len(modules) != 1:
            raise ValueError("An expert module must have its own FSDP group")
        if world_sharded:
            if parallel_dims.cp_enabled:
                raise ValueError("World FSDP groups currently require CP=1")
            if expert:
                raise ValueError("World FSDP groups cannot contain EP parameters")
            mesh = parallel_dims.world_mesh
            topology = mesh_topology(mesh, parallel_dims.local_world_size)
        else:
            mesh = (
                parallel_dims.meshes["efsdp"]
                if expert
                else parallel_dims.global_meshes["dense"]["fsdp"]
            )
            topology = fsdp_mesh_topology(parallel_dims, mesh, expert=expert)
        return {
            "params": params,
            "parameter_ids": parameter_ids,
            "modules": modules,
            "mesh": mesh,
            "shard_placement_fn": modules[0].shard_placement_fn if expert else None,
            "gradient_divide_factor": (
                parallel_dims.fsdp_gradient_divide_factor
                if world_sharded or expert
                else None
            ),
            "stream_compute": self.stream_manager.get_stream("GPU"),
            "stream_comm": self.stream_manager.get_stream(
                topology.physical_resources[0]
            ),
            "intra_size": topology.intra_size,
            "inter_size": topology.inter_size,
            "local_world_size": parallel_dims.local_world_size,
        }

    def _apply_fsdp2(self, config: FSDP2Config, parallel_dims: ParallelDims) -> None:
        if config.yccl:
            raise ValueError("Native FSDP2 pipeline execution does not support YCCL")
        if self.rank_plan.fsdp is None:
            raise ValueError("fsdp_groups is not set")
        fsdp_groups = self.rank_plan.fsdp.module_groups()
        param_owners = self._resolve_fsdp_param_owners(fsdp_groups)
        self._validate_fsdp_groups(fsdp_groups, param_owners)
        for group_id, module_ids in fsdp_groups.items():
            kwargs = self._fsdp_provider_kwargs(group_id, module_ids, parallel_dims)
            if kwargs["params"]:
                self.fsdp_providers[group_id] = FSDP2OpProvider(
                    **kwargs, mp_policy_config=config.mp_policy
                )

    def _resolve_fsdp_group(
        self, fsdp_group_id: str, module_ids: list[str]
    ) -> tuple[list[nn.Parameter], list[nn.Module], list[int]]:
        fsdp_group_param_ids = self.rank_plan.fsdp_group_param_ids()
        if fsdp_group_param_ids is None:
            modules = [self._pp_modules_flat[mid] for mid in module_ids]
            params = [
                parameter for module in modules for parameter in module.parameters()
            ]
            try:
                parameter_ids = [
                    self._parameter_object_id_to_metadata_id[id(parameter)]
                    for parameter in params
                ]
            except KeyError as error:
                raise ValueError(
                    f"Cannot resolve metadata ID for FSDP parameter in group {fsdp_group_id!r}"
                ) from error
            return params, modules, parameter_ids
        requested_ids = fsdp_group_param_ids.get(fsdp_group_id)
        if requested_ids is None:
            raise ValueError(f"Missing parameter IDs for FSDP group {fsdp_group_id!r}")
        resolved: list[tuple[nn.Parameter, str, str]] = []
        for parameter_id in requested_ids:
            runtime = self._parameter_id_to_runtime.get(parameter_id)
            if runtime is None:
                raise ValueError(
                    f"Cannot resolve parameter ID {parameter_id} for FSDP "
                    f"group {fsdp_group_id!r}"
                )
            owner_module_id, parameter_name = runtime
            if owner_module_id not in module_ids:
                raise ValueError(
                    f"Parameter {parameter_id} ({parameter_name}) is owned by "
                    f"module {owner_module_id!r}, which is not listed for "
                    f"FSDP group {fsdp_group_id!r}"
                )
            parameter = dict(
                self._pp_modules_flat[owner_module_id].named_parameters()
            ).get(parameter_name)
            if parameter is None:
                raise ValueError(
                    f"Cannot resolve live parameter {parameter_name!r} on module "
                    f"{owner_module_id!r}"
                )
            resolved.append((parameter, owner_module_id, parameter_name))
        expected_projection = next(
            (
                projection
                for projection in ("up_proj", "gate_proj", "down_proj")
                if fsdp_group_id.endswith(f".{projection}")
            ),
            None,
        )
        if expected_projection is not None and (
            len(resolved) != 1 or resolved[0][2] != expected_projection
        ):
            raise ValueError(
                f"FSDP group {fsdp_group_id!r} expected parameter "
                f"{expected_projection!r}, got "
                f"{[parameter_name for _, _, parameter_name in resolved]}"
            )
        resolved_module_ids = list(
            dict.fromkeys(owner_module_id for _, owner_module_id, _ in resolved)
        )
        return (
            [parameter for parameter, _, _ in resolved],
            [self._pp_modules_flat[module_id] for module_id in resolved_module_ids],
            list(requested_ids),
        )

    def ya_fsdp_get_handles(
        self,
        config: YaFSDPConfig,
        parallel_dims: ParallelDims,
    ) -> tuple[
        Handle | None,
        dict[torch.distributed.ProcessGroup, Handle | None] | None,
    ]:
        if not config.yccl:
            return None, None
        meshes = [parallel_dims.global_meshes["dense"]["fsdp"]]
        if parallel_dims.ep_enabled:
            meshes.append(parallel_dims.meshes["efsdp"])
        if any(group.mesh == "world" for group in self.rank_plan.fsdp.groups.values()):
            meshes.append(parallel_dims.world_mesh)
        handles = {}
        # Construct communicators in the same order on every PP rank, even if a
        # particular stage has no parameters on one of the meshes.
        for mesh in meshes:
            process_group = mesh.get_group()
            if process_group in handles:
                continue
            topology = mesh_topology(mesh, parallel_dims.local_world_size)
            rank = mesh.get_local_rank()
            handles[process_group] = build_yccl_handle(
                process_group=process_group,
                inter_node_rank=rank // topology.intra_size,
                intra_node_rank=rank % topology.intra_size,
                all_gather_stages=config.yccl_all_gather_stages,
                all_gather_send_stages=config.yccl_all_gather_send_stages,
            )
        return None, handles

    def _resolve_fsdp_param_owners(
        self, fsdp_groups: dict[str, list[str]]
    ) -> dict[int, tuple[str, ...]]:
        owners: dict[int, list[str]] = {}
        for fsdp_group_id, module_ids in fsdp_groups.items():
            params, modules, parameter_ids = self._resolve_fsdp_group(
                fsdp_group_id, module_ids
            )
            for param in params:
                owners.setdefault(id(param), []).append(fsdp_group_id)
            del params, modules, parameter_ids
        return {
            parameter_id: tuple(group_ids) for parameter_id, group_ids in owners.items()
        }

    def _validate_fsdp_groups(
        self,
        fsdp_groups: dict[str, list[str]],
        param_owners: dict[int, tuple[str, ...]],
    ) -> dict[str, int]:
        for group_ids in param_owners.values():
            if len(group_ids) > 1:
                raise ValueError(
                    "Parameters assigned to multiple FSDP providers in groups "
                    f"{group_ids!r}"
                )

        group_sizes: dict[str, int] = {}
        for fsdp_group_id, module_ids in fsdp_groups.items():
            params, modules, parameter_ids = self._resolve_fsdp_group(
                fsdp_group_id, module_ids
            )
            if params:
                group_sizes[fsdp_group_id] = sum(
                    param.numel() * param.element_size() for param in params
                )
            for param in params:
                if param_owners.get(id(param)) != (fsdp_group_id,):
                    raise ValueError(
                        f"Parameter ownership changed while validating FSDP group "
                        f"{fsdp_group_id!r}"
                    )
            del params, modules, parameter_ids
        return group_sizes

    def _init_ya_fsdp_groups(
        self,
        config: YaFSDPConfig | FakeFSDPConfig,
        parallel_dims: ParallelDims,
        fsdp_plan: RankFSDPPlan,
        fsdp_groups: dict[str, list[str]],
        group_sizes: dict[str, int],
    ) -> None:
        if isinstance(config, FakeFSDPConfig):
            yccl_handle, process_group_to_yccl_handle = None, None
        else:
            yccl_handle, process_group_to_yccl_handle = self.ya_fsdp_get_handles(
                config, parallel_dims
            )
        ordered_group_ids = sorted(
            group_sizes, key=group_sizes.__getitem__, reverse=True
        )
        for fsdp_group_id in ordered_group_ids:
            kwargs = self._fsdp_provider_kwargs(
                fsdp_group_id, fsdp_groups[fsdp_group_id], parallel_dims
            )
            curr_yccl_handle = (
                process_group_to_yccl_handle[kwargs["mesh"].get_group()]
                if process_group_to_yccl_handle is not None
                else yccl_handle
            )
            provider_type = YaFSDPOpProvider
            if isinstance(config, FakeFSDPConfig):
                provider_type = FakeFSDPOpProvider
                if fsdp_plan.groups[fsdp_group_id].mesh == "world":
                    fake_config = replace(
                        config.runtime_config(),
                        fake_fsdp_size=config.fake_fsdp_size * parallel_dims.pp,
                    )
                else:
                    fake_config = config.runtime_config_for_mesh(
                        kwargs["mesh"], parallel_dims.fsdp
                    )
                kwargs["fake_config"] = fake_config
                kwargs["rendezvous_scope"] = self
                communication_topology = FakeFSDPOpProvider.simulated_topology(
                    fake_config
                )
                kwargs["stream_comm"] = self.stream_manager.get_stream(
                    communication_topology.physical_resources[0]
                )
            self.fsdp_providers[fsdp_group_id] = provider_type(
                **kwargs,
                mp_policy_config=config.mp_policy,
                yccl_handle=curr_yccl_handle,
                reshard_after_forward=config.reshard_after_forward,
            )
            self.fsdp_providers[fsdp_group_id].param_group._module_fqn = fsdp_group_id
            del kwargs

        # Shared-state fallback assignment relies on the schedule's group order.
        self.fsdp_providers = {
            fsdp_group_id: self.fsdp_providers[fsdp_group_id]
            for fsdp_group_id in fsdp_groups
            if fsdp_group_id in self.fsdp_providers
        }
        if config.reshard_after_forward:
            groups_per_module = Counter(
                module_id
                for module_ids in fsdp_groups.values()
                for module_id in set(module_ids)
            )
            init_shared_state(
                fsdp_op_providers=self.fsdp_providers,
                device=self.device,
                fsdp_group_to_data_buffer_ctx_idx=fsdp_plan.group_to_data_buffer(),
                fsdp_group_to_grad_buffer_ctx_idx=fsdp_plan.group_to_grad_buffer(),
                data_buffers=fsdp_plan.data_buffer_sizes,
                grad_buffers=fsdp_plan.grad_buffer_sizes,
                yccl_handle=yccl_handle,
                process_group_to_yccl_handle=process_group_to_yccl_handle,
                num_data_buffers_per_process_group=max(
                    2, max(groups_per_module.values(), default=0)
                ),
            )

    def _apply_ya_fsdp(
        self, config: YaFSDPConfig | FakeFSDPConfig, parallel_dims: ParallelDims
    ) -> None:
        if self.rank_plan.fsdp is None:
            raise ValueError("fsdp_groups is not set")
        fsdp_plan = self.rank_plan.fsdp
        fsdp_groups = fsdp_plan.module_groups()
        param_owners = self._resolve_fsdp_param_owners(fsdp_groups)
        group_sizes = self._validate_fsdp_groups(fsdp_groups, param_owners)
        del param_owners
        self._init_ya_fsdp_groups(
            config, parallel_dims, fsdp_plan, fsdp_groups, group_sizes
        )

    def apply_cp(
        self,
        config: CPConfig,
        cp_mesh: DeviceMesh,
        comm_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        self.cp_mesh = cp_mesh
        self.cp_comm_group = (
            comm_group if comm_group is not None else self.cp_mesh.get_group()
        )
        for module in self._pp_modules_flat.values():
            if isinstance(module, CPModule):
                module.apply_cp(config, cp_mesh, comm_group)

    def apply_compile(self, config: CompileConfig) -> Self:
        """Apply a nested compile config to the flat PP modules.

        The non-PP models apply ``compile`` by recursing through submodules
        (``LanguageModel`` -> ``transformer`` -> ``block`` -> ...). ``PPModel``
        holds those submodules flattened, keyed by their original FQN in
        ``self.module_prefixes``. We therefore flatten the nested config into
        dotted field paths (e.g. ``transformer.block.pre_attn_norm``) and match
        each path against the (normalized) module prefix as a suffix.

        ``config`` is the ``TrainModelCompileConfig`` the optimizations pass in:
        its ``base`` field holds the wrapped model's compile config and its
        ``loss`` field the loss compile config.
        """
        base_config = getattr(config, "base", None)
        if base_config is not None:
            flat = _flatten_compile_config(base_config)
            for module_id, module in self._pp_modules_flat.items():
                if not isinstance(module, CompiledModuleBase):
                    continue
                normalized = _normalize_module_prefix(self.module_prefixes[module_id])
                node = _match_compile_config(normalized, flat)
                if node is not None:
                    module.apply_compile(node)

        loss_config = getattr(config, "loss", None)
        if loss_config is not None:
            for module_id, module in self._pp_modules_flat.items():
                # The loss is a single top-level module ("loss"); let its own
                # apply_compile handle any internal structure.
                if self.module_prefixes[module_id] == "loss" and isinstance(
                    module, CompiledModuleBase
                ):
                    module.apply_compile(loss_config)
        return self

    def apply_float8(self, config: Float8Config) -> None:
        experts = {
            module_id: module
            for module_id, module in self._pp_modules_flat.items()
            if isinstance(module, MoEMLP)
        }
        if not experts:
            return
        # Flattening removes parent-level optimization boundaries. Ask the
        # original hierarchy which experts it would convert, without storage.
        with torch.device("meta"):
            original = self.config.build_module()
            if not isinstance(original, Float8Module):
                raise TypeError("The original PP model does not support FP8 dispatch")
            original.apply_float8(config)
            selected = {
                prefix: isinstance(module.forward_impl, FP8ForwardImpl)
                for prefix, module in original.named_modules()
                if isinstance(module, MoEMLP)
            }
        del original
        for module_id in experts:
            prefix = self.module_prefixes[module_id]
            if prefix not in selected:
                raise ValueError(
                    f"PP expert {prefix!r} is absent from the original model"
                )
        for module_id, module in experts.items():
            if selected[self.module_prefixes[module_id]]:
                module.apply_float8(config)

    def load_partial_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load non-PP model's state_dict into the PP modules.

        Each PP module is matched to a slice of the vanilla state_dict
        using the module prefix recorded during meta-run.
        """
        for module_id, module in self._pp_modules_flat.items():
            if not isinstance(module, torch.nn.Module):
                continue
            prefix = self.module_prefixes[module_id]
            if prefix:
                prefix = prefix + "."
            child_sd = {k: v for k, v in state_dict.items() if k.startswith(prefix)}
            load_state_dict_into_module(module, child_sd, prefix)

    def forward(self, /, *, batch: Batch) -> torch.Tensor:
        raise RuntimeError(
            "PPModel does not support plain forward(batch=...). "
            "Use the ScheduleRunner returned by build_schedule_runner() instead."
        )

    def named_modules(self, memo=None, prefix: str = "", remove_duplicate: bool = True):  # type: ignore[override]
        for module_id, module in self._pp_modules_flat.items():
            meta_prefix = self.module_prefixes[module_id]
            if hasattr(module, "named_modules"):
                yield from module.named_modules(prefix=meta_prefix)

    @property
    def module_fqn_to_index_mapping(self) -> dict[str, int]:
        return {
            module_fqn: (
                1 + int(module_fqn.split(".")[2])
                if module_fqn.startswith("transformer.blocks.")
                else 0
            )
            for module_fqn, _ in self.named_modules()
        }

    def reset_activation_stats(self) -> None:
        self._activation_stats.clear()
        for wrapped_module in self._pp_modules_flat.values():
            module = unwrap_module(wrapped_module)
            if isinstance(module, ActivationStatsMixin):
                module.reset_activation_stats()

    def get_activation_stats(
        self,
    ) -> dict[str, tuple[list[torch.Tensor], ReduceOp, TransformOp]]:
        """Aggregate activation stats across this rank's pipeline-stage modules.

        Mirrors ``TransformerBlockDict.get_activation_stats``: because the PP
        modules are flattened into per-FQN entries (``transformer.blocks.<i>``),
        the default ``children()``-based traversal would emit one verbose,
        per-layer tag per block. Instead, drop numeric (``ModuleList`` /
        ``ModuleDict`` index) path segments so layers of the same kind merge
        under a single index-free tag, matching the non-pipelined model
        (e.g. ``transformer/blocks/attention/input/absmax``).
        """
        stats: dict[str, tuple[list[torch.Tensor], ReduceOp, TransformOp]] = {}
        for module_id, wrapped_module in self._pp_modules_flat.items():
            module = unwrap_module(wrapped_module)
            if not isinstance(module, ActivationStatsMixin):
                continue
            prefix = self.module_prefixes[module_id]
            canonical = "/".join(
                part for part in prefix.split(".") if part and not part.isdigit()
            )
            for tag, (values, op, transform) in module.get_activation_stats().items():
                full_tag = f"{canonical}/{tag}" if canonical else tag
                merged, merged_op, merged_transform = stats.setdefault(
                    full_tag, ([], op, transform)
                )
                if op != merged_op or transform != merged_transform:
                    raise ValueError(
                        f"Inconsistent reduction or transform for {full_tag}."
                    )
                merged.extend(values)
        return stats

    @property
    def canonical_fqn_to_index_mapping(self) -> dict[str, int]:
        return {
            fqn.removeprefix(self._canonical_prefix): index
            for fqn, index in self.fqn_to_index_mapping.items()
        }

    @property
    def canonical_index_to_fqns_mapping(self) -> dict[int, list[str]]:
        return {
            index: [fqn.removeprefix(self._canonical_prefix) for fqn in fqns]
            for index, fqns in self.index_to_fqns_mapping.items()
        }

    @property
    def canonical_fqn_to_shard_dim_mapping(self) -> dict[str, int]:
        return {
            fqn.removeprefix(self._canonical_prefix): dim
            for fqn, dim in super().canonical_fqn_to_shard_dim_mapping.items()
        }

    def convert_state_dict_to_canonical(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Any]:
        # ``to_canonical`` feeds this the model's own (wrapper-prefixed) FQNs.
        result = dict(state_dict)
        for module_id, module in self._pp_modules_flat.items():
            if not isinstance(module, MoEMLP):
                continue
            prefix = self.module_prefixes[module_id]
            sub_state_dict = {
                key.removeprefix(prefix + "."): value
                for key, value in state_dict.items()
                if key.startswith(prefix + ".")
            }
            if not sub_state_dict:
                continue
            converted = module.convert_state_dict_to_canonical(sub_state_dict)
            for key, value in converted.items():
                result[f"{prefix}.{key}"] = value
        # Drop the wrapper prefix so the result shares TrainModel's namespace.
        return {
            key.removeprefix(self._canonical_prefix): value
            for key, value in result.items()
        }

    def convert_state_dict_from_canonical(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Any]:
        # ``from_canonical`` feeds this unprefixed (canonical) keys; restore the
        # wrapper prefix so keys match this model's actual parameter FQNs.
        state_dict = {
            f"{self._canonical_prefix}{key}": value for key, value in state_dict.items()
        }
        result = dict(state_dict)
        for module_id, module in self._pp_modules_flat.items():
            if not isinstance(module, MoEMLP):
                continue
            prefix = self.module_prefixes[module_id]
            sub_state_dict = {
                key.removeprefix(prefix + "."): value
                for key, value in state_dict.items()
                if key.startswith(prefix + ".")
            }
            if not sub_state_dict:
                continue
            converted = module.convert_state_dict_from_canonical(sub_state_dict)
            for key, value in converted.items():
                result[f"{prefix}.{key}"] = value
        return result

    def validate_pp_model(self, config):
        with torch.device("meta"):
            ref_model = config.build_module()
        for prefix in self.module_prefixes.values():
            if prefix == "":
                continue
            pp_module = operator.attrgetter(prefix)(self)
            try:
                ref_module = operator.attrgetter(prefix)(ref_model)
            except AttributeError as err:
                raise err
            for pp_name, pp_param in pp_module.named_parameters():
                for ref_name, ref_param in ref_module.named_parameters():
                    if ref_name == pp_name:
                        assert pp_param.shape == ref_param.shape, (
                            f"Shape mismatch at {prefix}, {pp_param.shape} != {ref_param.shape}"
                        )
                        assert pp_param.dtype == ref_param.dtype, (
                            f"Dtype mismatch at {prefix}, {pp_param.dtype} != {ref_param.dtype}"
                        )
                        assert pp_param.requires_grad == ref_param.requires_grad, (
                            f"requires_grad mismatch at {prefix}, {pp_param.requires_grad} != {ref_param.requires_grad}"
                        )
