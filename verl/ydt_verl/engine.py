from __future__ import annotations

import os
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypedDict, cast

import torch
from transformers import AutoConfig, set_seed
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.workers.config.engine import EngineConfig
from verl.workers.engine import BaseEngine
from verl.workers.engine.utils import detach_tree, postprocess_batch_func, prepare_micro_batches
from ydt_rl import PolicyBatch, PolicyRuntime, RuntimeConfig, Topology
from ydt_rl.checkpoint import CheckpointStorage
from ydt_rl.config import snapshot_config, structure_config
from ydt_rl.contracts import EntropyMode
from ydt_rl.offload import move_model, move_optimizer_state

from ydt_verl.checkpoint import EngineCheckpointer

if TYPE_CHECKING:
    from collections.abc import Generator

    from tensordict import TensorDict
    from verl.trainer.config import CheckpointConfig
    from verl.workers.config.optimizer import OptimizerConfig
    from ydt_rl.config import ActorConfig, ReferenceConfig
    from ydt_rl.roles import ActorPolicy, ReferencePolicy


type ModelOutput = dict[str, torch.Tensor]


class LossFunction(Protocol):
    def __call__(
        self,
        *,
        model_output: ModelOutput,
        data: TensorDict,
        dp_group: torch.distributed.ProcessGroup | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]: ...


class EngineOutput(TypedDict):
    loss: list[float]
    metrics: dict[str, Any]
    model_output: ModelOutput


@dataclass
class YDTEngineConfig(EngineConfig):
    _mutable_fields = EngineConfig._mutable_fields | {"runtime", "optimizer_offload"}

    strategy: str = "ydt"
    runtime: RuntimeConfig | None = None
    # None distinguishes omitted aliases from explicit overrides of native YDT config.
    forward_only: bool | None = None  # type: ignore[assignment]
    param_offload: bool | None = None  # type: ignore[assignment]
    optimizer_offload: bool | None = None  # type: ignore[assignment]
    use_dynamic_bsz: bool | None = None  # type: ignore[assignment]
    dtype: str | None = None  # type: ignore[assignment]
    checkpoint_storage: str = "shared"

    def __post_init__(self) -> None:
        super().__post_init__()  # type: ignore[no-untyped-call]
        CheckpointStorage(self.checkpoint_storage)
        if isinstance(self.runtime, Mapping):
            self.runtime = structure_config(self.runtime)

        if self.runtime is None:
            raise ValueError("YDTEngine requires native YDT runtime configuration")
        actor, reference = self.runtime.actor, self.runtime.reference
        if (actor is None) == (reference is None):
            raise ValueError("Each YDT engine must own exactly one actor or reference role")
        role = actor if actor is not None else reference
        assert role is not None
        expected = {
            "forward_only": reference is not None,
            "param_offload": role.parameter_offload,
            "optimizer_offload": actor.optimizer_offload if actor is not None else False,
            "use_dynamic_bsz": role.microbatch.max_tokens is not None,
            "max_token_len_per_gpu": role.microbatch.max_tokens,
            "micro_batch_size_per_gpu": role.microbatch.max_samples,
            "infer_max_token_len_per_gpu": role.microbatch.max_tokens,
            "infer_micro_batch_size_per_gpu": role.microbatch.max_samples,
        }
        for name, native in expected.items():
            supplied = getattr(self, name)
            if native is not None and supplied is not None and supplied != native:
                raise ValueError(f"engine.{name} conflicts with native YDT configuration")
            setattr(self, name, native)
        if self.strategy != "ydt":
            raise ValueError("YDTEngineConfig requires strategy=ydt")
        if self.dtype is not None:
            raise ValueError("Configure precision through native YDT model and optimizations")
        if self.full_determinism:
            raise NotImplementedError("Engine full_determinism has not been implemented for YDT kernels")
        if self.use_fused_kernels:
            raise ValueError("Configure fused logprobs through runtime.fused_lm_head_impl")
        if actor is not None and actor.mtp is not None:
            raise NotImplementedError("Upstream MTP loss is not supported by YDT engine")
        if self.router_replay.mode == "R2":
            raise NotImplementedError("YDT supports rollout router replay (R3) only")
        if self.router_replay.mode == "R3" and (actor is None or not actor.router_replay):
            raise ValueError("Enable R3 through runtime.actor.router_replay on the actor")


class YDTEngine(BaseEngine):
    def __init__(
        self,
        model_config: Mapping[str, Any] | None = None,
        engine_config: YDTEngineConfig | None = None,
        optimizer_config: OptimizerConfig | None = None,
        checkpoint_config: CheckpointConfig | None = None,
    ) -> None:
        if engine_config is None or engine_config.runtime is None:
            raise ValueError("YDTEngine requires native YDT runtime configuration")
        if optimizer_config is not None:
            raise ValueError("Configure the optimizer in engine_config.runtime.actor.optimizer")
        # TrainingWorker fills batching aliases after Hydra instantiates the config.
        engine_config.__post_init__()

        self.config = snapshot_config(engine_config.runtime)
        self.seed = engine_config.seed
        if (self.config.actor is None) == (self.config.reference is None):
            raise ValueError("Each YDT engine must own exactly one actor or reference role")
        self.forward_only = self.config.reference is not None
        if engine_config.forward_only and not self.forward_only:
            raise ValueError("forward_only requires a native reference config")
        self._replay_spec: tuple[int, int, int] | None = None
        self._validate_model_config(model_config or {})

        world_size = torch.distributed.get_world_size()
        # Ray's visible device count is separate from its worker count per physical node.
        local_world_size = os.environ.get("RAY_LOCAL_WORLD_SIZE", os.environ.get("LOCAL_WORLD_SIZE"))
        if local_world_size is None:
            if world_size > 1:
                raise ValueError(
                    "Multi-rank YDT engines require RAY_LOCAL_WORLD_SIZE or LOCAL_WORLD_SIZE "
                    "from the launcher"
                )
            local_world_size = "1"
        self.topology = Topology(
            global_rank=torch.distributed.get_rank(),
            world_size=world_size,
            local_world_size=int(local_world_size),
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        self.checkpoint_config = checkpoint_config
        self.checkpoint_storage = CheckpointStorage(engine_config.checkpoint_storage)
        self.checkpointer: EngineCheckpointer | None = None
        self.runtime: PolicyRuntime | None = None
        self._can_initialize = True

    def _validate_model_config(self, model_config: Mapping[str, Any]) -> None:
        source = AutoConfig.from_pretrained(str(self.role_config.model.local_path), trust_remote_code=False)
        text_config = getattr(source, "text_config", None)
        # The rollout's scalar HF override does not reach a VLM's nested text config.
        if text_config is not None and getattr(text_config, "tie_word_embeddings", False):
            raise NotImplementedError("VLMs with tied text embeddings are not supported by the VERL engine")
        if self.config.actor is not None and self.config.actor.router_replay:
            router = text_config if text_config is not None else source
            if not getattr(router, "num_experts", None):
                raise ValueError("R3 requires a MoE model")
            self._replay_spec = (router.num_hidden_layers, router.num_experts_per_tok, router.num_experts)

        for name in ("path", "hf_config_path", "tokenizer_path"):
            path = model_config.get(name)
            if (
                path is not None
                and Path(path).expanduser().resolve() != self.role_config.model.local_path.resolve()
            ):
                raise ValueError(f"VERL model.{name} conflicts with native YDT model.local_path")
        if model_config.get("custom_chat_template") is not None:
            raise ValueError("Save the chat template in the source tokenizer before training/export")
        if model_config.get("override_config"):
            raise ValueError("Use the native HF model config; VERL override_config is not applied")
        if model_config.get("use_fused_kernels", False):
            raise ValueError("Configure fused logprobs through runtime.fused_lm_head_impl")
        checkpointing = model_config.get("enable_gradient_checkpointing")
        if checkpointing is not None and checkpointing != (
            self.role_config.optimizations.activation_checkpointing is not None
        ):
            raise ValueError("VERL gradient checkpointing conflicts with native YDT optimizations")
        lora = model_config.get("lora")
        if (
            model_config.get("lora_rank", 0)
            or model_config.get("lora_adapter_path")
            or (lora is not None and lora.get("rank", 0))
        ):
            raise NotImplementedError("Upstream LoRA settings are not supported by YDT engine")
        mtp = model_config.get("mtp")
        if mtp is not None and mtp.get("enable", False) and mtp.get("enable_train", False):
            raise NotImplementedError("Upstream MTP loss is not supported by YDT engine")
        if model_config.get("enable_activation_offload", False):
            raise NotImplementedError("Upstream activation offload is not supported by YDT engine")

    def initialize(self) -> None:
        if not self._can_initialize:
            raise RuntimeError(
                "YDT engine initialization is single-use; start fresh workers to reset or retry"
            )
        self._can_initialize = False
        set_seed(self.seed)
        self.runtime = PolicyRuntime.build(self.config, self.topology)
        if not self.forward_only:
            self.checkpointer = EngineCheckpointer(
                self.actor, self.checkpoint_config, storage=self.checkpoint_storage
            )
        else:
            self.policy.model.requires_grad_(False)
        self._auto_offload()

    def close(self) -> None:
        self._can_initialize = False
        try:
            if self.checkpointer is not None:
                self.checkpointer.close()
        finally:
            self.checkpointer = None
            self.runtime = None

    def _auto_offload(self) -> None:
        self.to(
            "cpu",
            model=self.is_param_offload_enabled,
            optimizer=self.is_optimizer_offload_enabled,
            grad=self.is_param_offload_enabled,
        )

    @property
    def role_config(self) -> ActorConfig | ReferenceConfig:
        config = self.config.reference if self.forward_only else self.config.actor
        assert config is not None
        return config

    @property
    def policy(self) -> ActorPolicy | ReferencePolicy:
        if self.runtime is None:
            raise RuntimeError("Initialize the engine before execution")
        policy = self.runtime.reference if self.forward_only else self.runtime.actor
        assert policy is not None
        return policy

    @property
    def actor(self) -> ActorPolicy:
        if self.runtime is None:
            raise RuntimeError("Initialize the engine before training")
        assert self.runtime.actor is not None
        return self.runtime.actor

    @property
    def is_param_offload_enabled(self) -> bool:
        return self.role_config.parameter_offload

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return self.config.actor is not None and self.config.actor.optimizer_offload

    @contextmanager
    def train_mode(self, **kwargs: Any) -> Generator[None, None, None]:
        if self.forward_only:
            raise RuntimeError("Reference engine cannot train")

        self.to(self.topology.device, model=True, optimizer=False, grad=True)
        try:
            yield
        finally:
            if not kwargs.get("disable_auto_offload", False):
                self._auto_offload()

    @contextmanager
    def eval_mode(self, **kwargs: Any) -> Generator[None, None, None]:
        self.to(self.topology.device, model=True, optimizer=False, grad=False)
        try:
            with torch.no_grad():
                yield
        finally:
            if not kwargs.get("disable_auto_offload", False):
                self._auto_offload()

    def optimizer_zero_grad(self) -> None:
        self.actor.optimizer_zero_grad()

    def optimizer_step(self) -> float:
        self.to(self.topology.device, model=True, optimizer=True, grad=True)
        norm = self.actor.optimizer_step()
        self.optimizer_zero_grad()
        return norm

    def lr_scheduler_step(self) -> float:
        return self.actor.lr_scheduler_step()

    def get_data_parallel_size(self) -> int:
        cp = self.role_config.optimizations.parallelism
        degree = cp.cp.degree if cp is not None and cp.cp is not None else 1
        return self.topology.world_size // degree

    def get_data_parallel_rank(self) -> int:
        return self.topology.global_rank // (self.topology.world_size // self.get_data_parallel_size())

    def get_data_parallel_group(self) -> torch.distributed.ProcessGroup | None:
        if self.policy.parallel_dims is not None:
            return self.policy.parallel_dims.global_meshes["dataloading"]["dp"].get_group()
        group = self.policy.data_parallel_group
        return group if group is not None else torch.distributed.group.WORLD

    def is_mp_src_rank_with_outputs(self) -> bool:
        return self.topology.global_rank % (self.topology.world_size // self.get_data_parallel_size()) == 0

    def get_per_tensor_param(
        self, layered_summon: bool = False, base_sync_done: bool = True
    ) -> tuple[Generator[tuple[str, torch.Tensor], None, None], None]:
        def weights() -> Generator[tuple[str, torch.Tensor], None, None]:
            with self.eval_mode():
                yield from self.actor.iter_hf_weights()

        return weights(), None

    def to(
        self, device: str | torch.device, model: bool = True, optimizer: bool = True, grad: bool = True
    ) -> None:
        if grad and not model:
            raise ValueError("Gradient placement requires model=True")
        if not (model or optimizer):
            return
        target = self.topology.device if str(device) in ("device", "cuda") else torch.device(device)
        if target not in (torch.device("cpu"), self.topology.device):
            raise ValueError("Placement target must be CPU or this rank's device")

        if model:
            if not grad and any(
                parameter.grad is not None and parameter.device != target
                for parameter in self.policy.model.parameters()
            ):
                raise RuntimeError(
                    "Weights-only moves with accumulated gradients are unsupported; "
                    "use grad=True or finish/clear the optimizer step first"
                )
            move_model(self.policy.model, target)
        if optimizer and not self.forward_only:
            for actor_optimizer in self.actor.optimizers:
                move_optimizer_state(
                    actor_optimizer, target, self.actor.optimizer_host_buffers.setdefault(actor_optimizer, {})
                )

    def save_checkpoint(
        self,
        local_path: str | Path,
        hdfs_path: str | None = None,
        global_step: int = 0,
        max_ckpt_to_keep: int | None = None,
        **kwargs: Any,
    ) -> None:
        if hdfs_path is not None or kwargs:
            raise NotImplementedError("Only synchronous local checkpoints are supported")
        with self.train_mode():
            self.to(self.topology.device, model=False, optimizer=True, grad=False)
            assert self.checkpointer is not None
            self.checkpointer.save(Path(local_path), global_step, max_ckpt_to_keep)

    def load_checkpoint(
        self,
        local_path: str | Path,
        hdfs_path: str | None = None,
        del_local_after_load: bool = False,
        **kwargs: Any,
    ) -> None:
        if hdfs_path is not None or kwargs:
            raise NotImplementedError("Only local checkpoint loading is supported")
        with self.train_mode():
            self.to(self.topology.device, model=False, optimizer=True, grad=False)
            assert self.checkpointer is not None
            self.checkpointer.load(Path(local_path), del_local_after_load)

    def export_hf(self, local_path: str | Path) -> None:
        with self.eval_mode():
            assert self.checkpointer is not None
            self.checkpointer.export(Path(local_path))

    def forward_backward_batch(
        self, data: TensorDict, loss_function: LossFunction | None, forward_only: bool = False
    ) -> EngineOutput:
        if self.forward_only and not forward_only:
            raise RuntimeError("Reference engine cannot run backward")
        if any(data[name].layout != torch.jagged for name in ("input_ids", "position_ids")):
            raise ValueError(
                "YDTEngine requires packed TensorDict inputs (jagged input_ids and position_ids)"
            )
        if tu.get_non_tensor_data(data, "pad_mode", DatasetPadMode.NO_PADDING) != DatasetPadMode.NO_PADDING:
            raise ValueError("YDTEngine requires pad_mode=no_padding")
        if self.forward_only and "routed_experts" in data:
            # The reference must choose experts using its own frozen weights.
            data = data.exclude("routed_experts")
        data = cast("TensorDict", data.clone().to(self.topology.device))
        return self._forward_packed(data, loss_function, forward_only)

    @staticmethod
    def _image_payloads(data: TensorDict) -> tuple[dict[str, Any] | None, ...] | None:
        if "multi_modal_inputs" not in data:
            return None
        payloads = tuple(data.get_non_tensor("multi_modal_inputs"))
        if not all(item is None or isinstance(item, Mapping) for item in payloads):
            raise ValueError("Each multimodal payload must be a mapping or None")
        return cast("tuple[dict[str, Any] | None, ...]", payloads)

    def _validate_payload(self, data: TensorDict) -> None:
        if "multi_modal_inputs" in data:
            payloads = data.get_non_tensor("multi_modal_inputs")
            if all(item is None or (isinstance(item, Mapping) and not item) for item in payloads):
                del data["multi_modal_inputs"]
        if self._replay_spec is None:
            if "routed_experts" in data:
                raise ValueError("Received routed_experts with actor router replay disabled")
            return

        routes = data.get("routed_experts", None)
        if routes is None or routes.layout != torch.jagged:
            raise ValueError("R3 requires packed routed_experts from rollout")
        if not torch.equal(routes.offsets(), data.get("input_ids").offsets()):
            raise ValueError("Token and routing sequence boundaries differ")
        layers, top_k, _ = self._replay_spec
        if routes.values().shape[1:] != (layers, top_k) or routes.dtype not in (
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise ValueError(f"Expected integer routed_experts with shape [tokens, {layers}, {top_k}]")

    def _replay_inputs(self, batch: TensorDict) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self._replay_spec is None:
            return None, None
        ids = batch.get("input_ids")
        routes = batch.get("routed_experts").values()
        # VERL pads PPO minibatches with zero-response sequences that have no real routes.
        # Replay the whole prompt for every real response, except the final unprocessed token.
        active = batch["response_mask"].sum(dim=-1) > 0
        mask = torch.repeat_interleave(active, ids.offsets().diff(), output_size=ids.values().numel())
        mask[ids.offsets()[1:] - 1] = False

        # Validate per microbatch to bound the temporary storage for sorting top-k IDs.
        _, _, num_experts = self._replay_spec
        ordered = routes.sort(dim=-1).values
        invalid = (ordered[..., 0] < 0) | (ordered[..., -1] >= num_experts)
        invalid |= (ordered[..., 1:] == ordered[..., :-1]).any(-1)
        if (invalid & mask[:, None]).any():
            raise ValueError("R3 requires distinct, in-range experts for every nonterminal token")
        return routes, mask

    def _forward_packed(
        self, data: TensorDict, loss_function: LossFunction | None, forward_only: bool
    ) -> EngineOutput:
        self._validate_payload(data)
        if loss_function is None and not forward_only:
            raise ValueError("Training requires a loss callback")
        mask = cast("torch.Tensor", data["loss_mask"])
        count = (mask.values() if mask.is_nested else mask).sum()
        torch.distributed.all_reduce(count, group=self.get_data_parallel_group())
        if loss_function is not None and count <= 0:
            raise ValueError("Training batch has no loss tokens")
        microbatch = self.role_config.microbatch
        tu.assign_non_tensor(
            data,
            dp_size=self.get_data_parallel_size(),
            batch_num_tokens=count.item(),
            use_dynamic_bsz=microbatch.max_tokens is not None,
            max_token_len_per_gpu=microbatch.max_tokens,
            micro_batch_size_per_gpu=microbatch.max_samples,
            # Native token budgets count complete sequences, before CP slicing.
            sp_size=1,
        )
        batches, indices = prepare_micro_batches(data, dp_group=self.get_data_parallel_group())

        temperature = tu.get_non_tensor_data(data, "temperature", 1.0)
        calculate_entropy = tu.get_non_tensor_data(data, "calculate_entropy", False)
        keep_outputs = forward_only or tu.get_non_tensor_data(data, "return_model_output", False)
        entropy_mode = EntropyMode.NONE
        if calculate_entropy:
            entropy_mode = EntropyMode.METRIC if forward_only else EntropyMode.LOSS
        outputs = []
        for batch in batches:
            ids = batch["input_ids"]
            positions = batch["position_ids"]
            if not torch.equal(ids.offsets(), positions.offsets()):
                raise ValueError("Token and position sequence boundaries differ")

            position_values = positions.values()
            if position_values.ndim > 1:
                if position_values.shape[0] not in (3, 4):
                    raise ValueError("Packed MRoPE requires three spatial channels and optional text channel")
                position_values = position_values[-3:].transpose(0, 1).contiguous()

            routes, replay_mask = self._replay_inputs(batch)
            result = self.policy.forward(
                PolicyBatch(
                    ids.values(),
                    position_values,
                    ids.offsets(),
                    self._image_payloads(batch),
                    routed_expert_ids=routes,
                    replay_token_mask=replay_mask,
                ),
                temperature=temperature,
                entropy=entropy_mode,
                training=not forward_only,
            )
            model_output: ModelOutput = {
                "log_probs": torch.nested.nested_tensor_from_jagged(result.log_probs, ids.offsets())
            }
            if result.entropy is not None:
                model_output["entropy"] = torch.nested.nested_tensor_from_jagged(
                    result.entropy, ids.offsets()
                )

            metrics: dict[str, Any]
            if loss_function is None:
                loss, metrics = torch.tensor(0.0, device=self.topology.device), {}
            else:
                loss, metrics = loss_function(
                    model_output=model_output, data=batch, dp_group=self.get_data_parallel_group()
                )

            if not forward_only:
                loss.backward()

            output: dict[str, Any] = {"loss": float(loss.detach()), "metrics": detach_tree(metrics)}
            if keep_outputs:
                output["model_output"] = detach_tree(model_output)
            outputs.append(output)
        return cast("EngineOutput", postprocess_batch_func(outputs, indices, data))
