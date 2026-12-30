# flake8: noqa: F722
from collections.abc import Iterable
from typing import Any, Self, cast

import attrs
import torch
import torch.nn as nn
import tyro
from jaxtyping import Float
from transformers.modeling_utils import PreTrainedModel

from ydt_core.adapters import (
    ModelWithHFStateDictAdapter,
    get_named_buffers,
    get_named_modules,
    get_named_parameters,
)
from ydt_core.data.batch import LMBatchBase
from ydt_core.data.sample import LMSample
from ydt_core.distributed.fsdp import FSDP2Config, FSDPConfig, FSDPModule
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.hf_format import HFFormat
from ydt_core.nn.models import ModelBase
from ydt_core.nn.models.language_model import LanguageModelCompileConfig
from ydt_core.nn.modules import ModuleConfigBase

HF_PRESERVE_DTYPE_PARAMS: tuple[str, ...] = (
    "hf_model.*.linear_attn.A_log",
    "hf_model.*.linear_attn.a_log_bias",
    "hf_model.*.linear_attn.dt_bias",
    "hf_model.*.linear_attn.norm.weight",
    "hf_model.*.linear_attn.o_norm.weight",
    "hf_model.*.input_layernorm.weight",
    "hf_model.*.post_attention_layernorm.weight",
    "hf_model.model.norm.weight",
    "hf_model.*.q_norm.weight",
    "hf_model.*.k_norm.weight",
    "hf_model.*.q_layernorm.weight",
    "hf_model.*.k_layernorm.weight",
    "hf_model.*.q_a_layernorm.weight",
    "hf_model.*.kv_a_layernorm.weight",
)


@attrs.define(slots=False)
class HFLanguageModelConfigBase[HFLanguageModelT: "HFLanguageModelBase"](
    ModuleConfigBase[HFLanguageModelT]
):
    config_dict: dict[str, Any] = tyro.MISSING
    preserve_dtype_params: tuple[str, ...] = attrs.field(
        default=HF_PRESERVE_DTYPE_PARAMS, kw_only=True
    )


class HFLanguageModelBase(
    FSDPModule,
    ModelBase[LMBatchBase[LMSample], torch.Tensor, LanguageModelCompileConfig],
    ModelWithHFStateDictAdapter,
):
    hf_model: PreTrainedModel
    config: HFLanguageModelConfigBase[Self]

    def __init__(
        self, *args: Any, config: HFLanguageModelConfigBase[Self], **kwargs: Any
    ):
        super().__init__(*args, config=config, **kwargs)

    def build_hf_config_dict(
        self,
        *,
        dtype: str | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        config_dict = self.hf_model.config.to_dict()
        if dtype is not None:
            config_dict["dtype"] = dtype
        config_dict.update(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
        )
        return config_dict

    @property
    def module_fqn_to_index_mapping(self) -> dict[str, int]:
        return {
            module_fqn: (
                1 + int(module_fqn.split(".")[3])
                if module_fqn.startswith("hf_model.model.layers.")
                else 0
            )
            for module_fqn, _ in get_named_modules(self)
        }

    @staticmethod
    def batch_to_kwargs(batch: LMBatchBase[LMSample]) -> dict[str, Any]:
        return {
            "input_ids": batch.input_ids.unsqueeze(0),
            "position_ids": batch.position_indices.unsqueeze(0),
            "cu_seq_lens_q": batch.sequence_data.offsets,
            "cu_seq_lens_k": batch.sequence_data.offsets,
            "max_length_q": batch.sequence_data.max_length,
            "max_length_k": batch.sequence_data.max_length,
        }

    def forward(
        self,
        batch: LMBatchBase[LMSample],
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
        **kwargs: dict[str, Any],
    ) -> torch.Tensor:
        return cast(
            "torch.Tensor",
            self.hf_model(**self.batch_to_kwargs(batch), **kwargs).logits.squeeze(0),
        )

    def fsdp_shard(self, config: FSDPConfig, parallel_dims: ParallelDims) -> None:
        if not isinstance(config, FSDP2Config):
            raise ValueError(f"{type(self).__name__} supports only FSDP2")
        fsdp_mesh = parallel_dims.meshes["fsdp"]
        config.fully_shard(
            self.hf_model.model.embed_tokens,
            mesh=fsdp_mesh,
            reshard_after_forward=config.reshard_after_forward,
        )
        for block in self.hf_model.model.layers:
            config.fully_shard(
                block,
                mesh=fsdp_mesh,
                reshard_after_forward=config.reshard_after_forward,
            )
        config.fully_shard(
            [self.hf_model.model.norm, self.hf_model.lm_head],
            mesh=fsdp_mesh,
            reshard_after_forward=False,
        )
        config.fully_shard(
            self,
            mesh=fsdp_mesh,
            reshard_after_forward=False,
        )

    @property
    def canonical_fqn_to_index_mapping(self) -> dict[str, int]:
        return {
            fqn: 1 + int(fqn.split(".")[2]) if fqn.startswith("model.layers.") else 0
            for fqn in self.canonical_fqns
        }

    def hf_fqn_to_index_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        # Replicated buffers still need a file in the HF checkpoint index.
        buffers = get_named_buffers(self.hf_model, persistent=True)
        return {
            fqn: 1 + int(fqn.split(".")[2]) if fqn.startswith("model.layers.") else 0
            for fqn in (
                *self.hf_fqns(hf_format=hf_format),
                *(name for name, _ in buffers),
            )
        }

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {f"hf_model.{key}": value for key, value in state_dict.items()}

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            key.removeprefix("hf_model."): value
            for key, value in state_dict.items()
            if key.startswith("hf_model.")
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (*(fqn for fqn, _ in get_named_parameters(self.hf_model)),)

    def set_debug_router(self) -> None: ...


class DebugRouter(nn.Module):
    def __init__(self, config: Any, weight: nn.Parameter):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.weight = weight

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = nn.functional.linear(
            hidden_states, self.weight
        )  # (seq_len, num_experts)
        router_logits = nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
        router_indices = (
            torch.arange(
                router_logits.size(0) * self.top_k,
                device=router_logits.device,
                dtype=torch.int32,
            ).view(router_logits.size(0), self.top_k)
            % self.num_experts
        )
        router_scores = router_logits.gather(dim=1, index=router_indices)
        return router_logits, router_scores, router_indices
