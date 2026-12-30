import inspect
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    COMBINE_TAG,
    DISPATCH_TAG,
    VLM_GATHER_VISION_FEATURES_TAG,
    ModuleId,
    SourceType,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.resources import (
    NETWORK_RESOURCES,
)
from ydt_core.experimental.distributed.pipeline_parallel.utils import (
    get_storage,
    mesh_to_resources,
)

from .meta import CPUObjectMeta, MetaList, TensorMeta
from .meta_object_manager import MetaObjectManager
from .utils import flatten_collection, flatten_named_leaves


class StageRegistrationHandler:
    """Handles registration logic of pipeline stages and their metadata.

    This class manages the registration process for different types of pipeline
    stages (forward, backward, grad_w) and their associated tensors. It creates
    relationships between stages and their inputs/outputs.
    """

    def __init__(self, meta_object_manager: MetaObjectManager) -> None:
        self.meta_object_manager = meta_object_manager
        # Keyed by ``stage_id``: activations are scoped to a single forward
        # call site, not to the underlying module instance.
        self.activation_ids: defaultdict[str, list[int]] = defaultdict(list)

    def register_activation_meta(self, stage_id: str, tensor: torch.Tensor) -> None:
        tensor_meta = self.meta_object_manager.create_tensor_metadata(
            tensor, SourceType.ACTIVATION
        )
        self.activation_ids[stage_id].append(tensor_meta.id)

    def get_stage_activations_meta(self, stage_id: str) -> list[TensorMeta]:
        ids = self.activation_ids[stage_id]
        return self.meta_object_manager.get_tensor_metas_from_ids(ids)

    def set_grad_meta(
        self, tensors: Sequence[Any], grads: Sequence[torch.Tensor | None]
    ) -> None:
        for input, grad in zip(tensors, grads, strict=True):
            if not isinstance(input, torch.Tensor):
                continue
            input_meta = self.meta_object_manager.get_tensor_metadata(input)
            if input_meta.grad is None and grad is not None:
                grad_meta = self.meta_object_manager.get_tensor_metadata(grad)
                input_meta.grad = grad_meta
                grad_meta.dynamic_group_name = input_meta.dynamic_group_name

    def link_storages(
        self, tensors: Sequence[torch.Tensor], tensors_override: Sequence[torch.Tensor]
    ) -> None:
        for tensor, tensor_with_storage in zip(tensors, tensors_override, strict=True):
            if tensor is None:
                continue
            if not self.meta_object_manager.is_tensor_metadata_registered(tensor):
                continue
            storage = get_storage(tensor_with_storage)
            self.meta_object_manager.assign_to_storage(tensor, storage)

    def register_params(self, module: torch.nn.Module) -> None:
        if not hasattr(module, "parameters"):
            return
        module_meta = self.meta_object_manager.get_module_metadata(module)
        # Order of the weights matters.
        # Need to preserve it during the actual init of the module in ScheduleRunner
        for param in module.parameters():
            param_meta = self.meta_object_manager.create_tensor_metadata(
                param, source=SourceType.PARAM
            )
            param_meta.owner_module_id = module_meta.id
            module_meta.register_param(param_meta)

    @staticmethod
    def _bind_var_names(
        fn: Callable[..., Any], args: Sequence[Any], kwargs: dict[str, Any]
    ) -> dict[int, str]:
        """Map tensor id() to the parameter name it was passed as."""
        result: dict[int, str] = {}
        try:
            sig = inspect.signature(fn)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            for name, value in bound.arguments.items():
                if isinstance(value, (list, tuple)):
                    for i, v in enumerate(value):
                        if isinstance(v, torch.Tensor):
                            result[id(v)] = f"{name}[{i}]"
                else:
                    result[id(value)] = name
        except (TypeError, ValueError):
            pass
        return result

    def register_forward_stage(
        self,
        stage_id: str,
        module_id: ModuleId,
        args: Sequence[Any],
        kwargs: dict[str, Any],
        outputs: Sequence[Any],
        fn: Callable[..., Any],
    ) -> None:
        inputs_meta_dict: dict[SourceType, MetaList] = defaultdict(list)
        outputs_meta_dict: dict[SourceType, MetaList] = defaultdict(list)
        tensors, non_tensors, _ = flatten_collection([args, kwargs])
        inputs = [*tensors, *non_tensors]

        # Tensor inputs must have already been registered
        inputs_meta = self.meta_object_manager.get_meta_list(inputs)
        outputs_meta = self.meta_object_manager.create_meta_list(
            outputs, SourceType.FWD_OUTPUT
        )

        args_meta = self.meta_object_manager.build_collection_meta(args)
        kwargs_meta = self.meta_object_manager.build_collection_meta(kwargs)

        # Bind parameter names to input tensor metas
        var_names = self._bind_var_names(fn, args, kwargs)
        for inp, meta in zip(inputs, inputs_meta, strict=False):
            name = var_names.get(id(inp), None)
            if name is not None:
                meta.bind_var_name(name)

        self.meta_object_manager.register_consumer_stage(
            inputs_meta, stage_id, StageType.FORWARD
        )
        self.meta_object_manager.register_producer_stage(
            outputs_meta, stage_id, StageType.FORWARD
        )

        inputs_meta_dict[SourceType.PARAM] = []
        inputs_meta_dict[SourceType.FWD_OUTPUT] = []
        for meta in inputs_meta:
            if isinstance(meta, TensorMeta):
                assert meta.source is not None
                inputs_meta_dict[meta.source].append(meta)
        outputs_meta_dict[SourceType.FWD_OUTPUT] = outputs_meta
        module_meta = self.meta_object_manager.modules_meta[module_id]
        resources = module_meta.physical_resources
        if module_meta.op_name in (
            DISPATCH_TAG,
            COMBINE_TAG,
            VLM_GATHER_VISION_FEATURES_TAG,
        ):
            meshes = [
                item if isinstance(item, DeviceMesh) else getattr(item, "cp_mesh", None)
                for item in non_tensors
            ]
            meshes = [mesh for mesh in meshes if isinstance(mesh, DeviceMesh)]
            selected_meshes: list[DeviceMesh | None] = list(meshes) or [None]
            resolved = {
                resource
                for mesh in selected_meshes
                for resource in mesh_to_resources(
                    mesh, self.meta_object_manager.local_world_size
                )
            }
            resources = tuple(
                resource for resource in NETWORK_RESOURCES if resource in resolved
            )
            resources = resources or ("GPU",)
        self.meta_object_manager.create_graph_stage(
            stage_id,
            module_id,
            StageType.FORWARD,
            inputs_meta_dict,
            outputs_meta_dict,
            args_meta,
            kwargs_meta,
            fn=fn,
            physical_resources=resources,
        )

    @staticmethod
    def _append_meta_by_source(
        meta_dict: dict[SourceType, MetaList],
        meta_list: list[TensorMeta],
    ) -> None:
        for meta in meta_list:
            source = meta.source
            assert source is not None
            meta_dict[source].append(meta)

    def _split_input_grads(
        self,
        input_tensors: Sequence[torch.Tensor],
        input_grads: Sequence[torch.Tensor | None],
    ) -> tuple[list[torch.Tensor], list[TensorMeta]]:
        """Split forward-input grads by the source of the input that produced them.

        Activation inputs (FWD_OUTPUT) feed the previous stage, so their grads are
        BWD_OUTPUT. Params passed as explicit tensor inputs (e.g. the expert
        weights into the MoE ``_prepare_weights`` op) are not reachable via
        ``module.parameters()`` in :meth:`register_backward_stage`, so their grads
        would otherwise be mislabeled BWD_OUTPUT and P2P-sent upstream; route them
        to GRAD instead and bind them to the owning param meta.
        """
        activation_grads: list[torch.Tensor] = []
        input_param_grads: list[TensorMeta] = []
        for input_tensor, grad in zip(input_tensors, input_grads, strict=True):
            if grad is None:
                continue
            if not self.meta_object_manager.is_tensor_metadata_registered(input_tensor):
                activation_grads.append(grad)
                continue
            input_meta = self.meta_object_manager.get_tensor_metadata(input_tensor)
            if input_meta.source != SourceType.PARAM:
                activation_grads.append(grad)
                continue
            if input_meta.grad is None:
                input_meta.grad = self.meta_object_manager.create_tensor_metadata(
                    grad, source=SourceType.GRAD
                )
            input_param_grads.append(input_meta.grad)
        return activation_grads, input_param_grads

    def register_backward_stage(
        self,
        stage_id: str,
        modules: Sequence[torch.nn.Module],
        inputs: Sequence[torch.Tensor],
        input_tensors: Sequence[torch.Tensor],
        input_grads: Sequence[torch.Tensor | None],
        gradw_activations: list[torch.Tensor],
    ) -> None:
        inputs_meta = self.meta_object_manager.create_tensor_meta_list(
            inputs, SourceType.BWD_OUTPUT
        )
        activation_grads, input_param_grads = self._split_input_grads(
            input_tensors, input_grads
        )
        outputs_meta = self.meta_object_manager.create_tensor_meta_list(
            activation_grads, SourceType.BWD_OUTPUT
        )
        gradw_activations_meta = self.meta_object_manager.create_tensor_meta_list(
            gradw_activations, SourceType.GRAD_W_ACTIVATION
        )

        modules_meta = [
            self.meta_object_manager.get_module_metadata(module) for module in modules
        ]
        activations_meta = self.get_stage_activations_meta(stage_id)

        params_meta = [
            param for meta in modules_meta for param in meta.parameters_meta()
        ]

        # Only include grads that were actually computed by this backward call.
        # We check the real parameter tensors (not the metadata): after zeroing grads
        # before backward, param.grad is non-None only if THIS backward computed it.
        grads = []
        for module in modules:
            if not hasattr(module, "parameters"):
                continue
            for param in module.parameters():
                if param.grad is None:
                    continue
                param_meta = self.meta_object_manager.get_tensor_metadata(param)
                if param_meta.grad is None:
                    param_meta.grad = self.meta_object_manager.create_tensor_metadata(
                        param.grad, source=SourceType.GRAD
                    )
                grads.append(param_meta.grad)

        # Grads of params passed as explicit tensor inputs are already collected
        # (and bound to their param meta) above; they are GRAD outputs too.
        grads.extend(input_param_grads)

        # Override grads if necessary
        fwd_stage_meta = self.meta_object_manager.get_stage_meta(
            stage_id, StageType.FORWARD
        )
        fwd_outputs = [
            fwd_output
            for fwd_output in fwd_stage_meta.get_outputs_meta(SourceType.FWD_OUTPUT)
            if isinstance(fwd_output, TensorMeta) and fwd_output.grad is not None
        ]
        fwd_inputs = [
            fwd_input
            for fwd_input in fwd_stage_meta.get_inputs_meta(SourceType.FWD_OUTPUT)
            if isinstance(fwd_input, TensorMeta) and fwd_input.grad is not None
        ]
        fwd_stage_meta.set_outputs_meta(SourceType.ACTIVATION, activations_meta)
        fwd_stage_meta.set_inputs_meta(SourceType.PARAM, params_meta)
        fwd_stage_meta.stage_requires_grad = True

        for i, fwd_output in enumerate(fwd_outputs):
            assert fwd_output.grad is not None
            old_meta = inputs_meta[i]
            if old_meta != fwd_output.grad:
                self.meta_object_manager.delete_tensor_metadata(old_meta)
                inputs_meta[i] = fwd_output.grad
        for i, fwd_input in enumerate(fwd_inputs):
            assert fwd_input.grad is not None
            old_meta = outputs_meta[i]
            if old_meta != fwd_input.grad:
                self.meta_object_manager.delete_tensor_metadata(old_meta)
                outputs_meta[i] = fwd_input.grad

        self.meta_object_manager.register_consumer_stage(
            inputs_meta, stage_id, StageType.BACKWARD
        )
        self.meta_object_manager.register_consumer_stage(
            activations_meta, stage_id, StageType.BACKWARD
        )
        self.meta_object_manager.register_consumer_stage(
            params_meta, stage_id, StageType.BACKWARD
        )
        self.meta_object_manager.register_producer_stage(
            outputs_meta, stage_id, StageType.BACKWARD
        )
        self.meta_object_manager.register_producer_stage(
            activations_meta, stage_id, StageType.FORWARD
        )

        inputs_meta_dict: dict[SourceType, MetaList] = defaultdict(
            list,
            {
                s: []
                for s in (
                    SourceType.BWD_OUTPUT,
                    SourceType.ACTIVATION,
                    SourceType.PARAM,
                )
            },
        )
        outputs_meta_dict: dict[SourceType, MetaList] = defaultdict(
            list,
            {
                s: []
                for s in (
                    SourceType.BWD_OUTPUT,
                    SourceType.GRAD_W_ACTIVATION,
                    SourceType.GRAD,
                )
            },
        )

        inputs_meta_list = [*inputs_meta, *activations_meta, *params_meta]
        outputs_meta_list = [*outputs_meta, *gradw_activations_meta, *grads]
        self._append_meta_by_source(inputs_meta_dict, inputs_meta_list)
        self._append_meta_by_source(outputs_meta_dict, outputs_meta_list)

        self.meta_object_manager.create_graph_stage(
            stage_id,
            fwd_stage_meta.module_id,
            StageType.BACKWARD,
            inputs_meta_dict,
            outputs_meta_dict,
            self.meta_object_manager.build_collection_meta([]),
            self.meta_object_manager.build_collection_meta({}),
            fn=fwd_stage_meta.fn,
        )

    def register_gradw_stage(
        self,
        stage_id: str,
        inputs: Sequence[torch.Tensor],
        outputs: Sequence[Any],
        params: list[torch.Tensor],
    ) -> None:
        inputs_meta_dict: dict[SourceType, MetaList] = defaultdict(list)
        outputs_meta_dict: dict[SourceType, MetaList] = defaultdict(list)

        inputs_meta = self.meta_object_manager.create_tensor_meta_list(
            inputs, SourceType.GRAD_W_ACTIVATION
        )
        outputs_meta = self.meta_object_manager.create_tensor_meta_list(
            outputs, SourceType.GRAD
        )
        params_meta = self.meta_object_manager.create_tensor_meta_list(
            params, SourceType.PARAM
        )

        self.meta_object_manager.register_consumer_stage(
            inputs_meta, stage_id, StageType.GRAD_W
        )
        self.meta_object_manager.register_producer_stage(
            outputs_meta, stage_id, StageType.GRAD_W
        )

        for param_meta, output_meta in zip(params_meta, outputs_meta, strict=True):
            param_meta.grad = output_meta

        inputs_meta_dict[SourceType.GRAD_W_ACTIVATION] = list(inputs_meta)
        outputs_meta_dict[SourceType.GRAD] = list(outputs_meta)

        fwd_stage_meta = self.meta_object_manager.get_stage_meta(
            stage_id, StageType.FORWARD
        )
        self.meta_object_manager.create_graph_stage(
            stage_id,
            fwd_stage_meta.module_id,
            StageType.GRAD_W,
            inputs_meta_dict,
            outputs_meta_dict,
            self.meta_object_manager.build_collection_meta([]),
            self.meta_object_manager.build_collection_meta({}),
        )

    def register_cpu_object(
        self,
        object: Any,
        args: list[Any] | None = None,
        kwargs: dict[str, Any] | None = None,
        object_tag: str | None = None,
    ) -> None:
        self.meta_object_manager.create_cpu_object_metadata(
            object, args, kwargs, object_tag
        )

    def register_inputs(self, inputs: Sequence[Any]) -> None:
        self.meta_object_manager.create_meta_list(inputs, SourceType.FWD_OUTPUT)

    def register_batch_inputs(self, inputs: dict[str, Any]) -> None:
        # Flatten each batch value so every tensor leaf — including those nested
        # inside registered dataclasses like SequenceData — is registered as an
        # is_input meta. (The batch is passed whole to the model, so no
        # reconstruction spec is needed here; only the leaf metas + names.)
        for name, leaf in flatten_named_leaves(inputs):
            meta_object = self.meta_object_manager.create_object_metadata(
                leaf, SourceType.FWD_OUTPUT
            )
            meta_object.bind_var_name(name)
            if isinstance(meta_object, TensorMeta | CPUObjectMeta):
                meta_object.is_input = True
