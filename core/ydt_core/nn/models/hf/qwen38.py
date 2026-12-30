from importlib import import_module
from typing import Any, ClassVar

import attrs
import torch

from ydt_core.data.batch import LMBatchBase
from ydt_core.data.sample import LMSample
from ydt_core.distributed.fsdp import FSDP2Config, FSDPConfig
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.hf_format import HFFormat

from ._base import (
    HF_PRESERVE_DTYPE_PARAMS,
    HFLanguageModelBase,
    HFLanguageModelConfigBase,
)


@attrs.define(slots=False)
class Qwen38HFLanguageModelConfig(HFLanguageModelConfigBase["Qwen38HFLanguageModel"]):
    type: ClassVar = "HF-Qwen3.8-MoE"
    preserve_dtype_params: tuple[str, ...] = attrs.field(
        default=(
            *HF_PRESERVE_DTYPE_PARAMS,
            "hf_model.*.hc_norm.weight",
            "hf_model.*.ple.norm_key.weight",
            "hf_model.*.ple.norm_query.weight",
            "hf_model.*.ple.norm_conv.weight",
        ),
        kw_only=True,
    )

    def build_module(self) -> "Qwen38HFLanguageModel":
        return Qwen38HFLanguageModel(self)


@attrs.define(slots=False)
class Qwen38DebugHFLanguageModelConfig(Qwen38HFLanguageModelConfig):
    type: ClassVar = "HF-Qwen3.8-debug"
    config_dict: dict[str, Any] = attrs.field(
        factory=lambda: {
            "model_type": "qwen4_exp_text",
            "architectures": ["Qwen4ExpForCausalLM"],
            "hidden_size": 64,
            "vocab_size": 128,
            "eos_token_id": 1,
            "bos_token_id": None,
            "num_hidden_layers": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "hc_count": 4,
            "hc_lowrank": 8,
            "ple_layer_ids": [2],
            "ple_embed_dim": 64,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 17,
            "make_ngram_vocab_size_divisible_by": 8,
            "seed": 1234,
            "split_ngram_parts": 1,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 4,
            "indexer_compress_ratio": 2,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
            "router_aux_loss_coef": 0.0,
            "max_position_embeddings": 262144,
            "use_cache": False,
            "output_gate_type": "sigmoid",
        }
    )


class Qwen38HFLanguageModel(HFLanguageModelBase):
    def __init__(self, config: Qwen38HFLanguageModelConfig) -> None:
        super().__init__(config=config)
        try:
            hf = import_module("transformers.models.qwen4_exp.modeling_qwen4_exp")
        except ModuleNotFoundError as error:
            if error.name is None or not error.name.startswith(
                "transformers.models.qwen4_exp"
            ):
                raise
            raise ImportError(
                "HF-Qwen3.8-debug requires Transformers with qwen4_exp support "
                "(the comparison baseline is Transformers 5.16.1)"
            ) from error
        hf_config = hf.Qwen4ExpTextConfig.from_dict(config.config_dict.copy())
        hf_config._attn_implementation = "eager"
        self.hf_model = hf.Qwen4ExpForCausalLM(hf_config)

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> tuple[str, ...]:
        return tuple(
            fqn.removeprefix("hf_model.")
            for fqn in self.fqn_to_index_mapping
            if fqn.startswith("hf_model.")
        )

    def forward(
        self,
        batch: LMBatchBase[LMSample],
        loss_scale_factor: float | torch.Tensor | None = None,
        **kwargs: dict[str, Any],
    ) -> torch.Tensor:
        lengths = batch.sequence_data.lengths_cpu.tolist()
        input_ids = torch.nn.utils.rnn.pad_sequence(
            list(torch.split(batch.input_ids, lengths)), batch_first=True
        )
        position_ids = torch.nn.utils.rnn.pad_sequence(
            list(torch.split(batch.position_indices, lengths)), batch_first=True
        )
        attention_mask = (
            torch.arange(input_ids.shape[1], device=input_ids.device)[None, :]
            < torch.tensor(lengths, device=input_ids.device)[:, None]
        )
        logits = self.hf_model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            use_cache=False,
            **kwargs,
        ).logits
        return torch.cat(
            [logits[index, :length] for index, length in enumerate(lengths)]
        )

    def fsdp_shard(self, config: FSDPConfig, parallel_dims: ParallelDims) -> None:
        if not isinstance(config, FSDP2Config):
            raise ValueError(f"{type(self).__name__} supports only FSDP2")
        mesh = parallel_dims.meshes["fsdp"]
        for module in (
            self.hf_model.model.embed_tokens,
            *self.hf_model.model.layers,
        ):
            config.fully_shard(
                module,
                mesh=mesh,
                reshard_after_forward=config.reshard_after_forward,
            )
        config.fully_shard(
            [self.hf_model.model.hyper_connection_mixer, self.hf_model.lm_head],
            mesh=mesh,
            reshard_after_forward=False,
        )
        config.fully_shard(
            self,
            mesh=mesh,
            reshard_after_forward=False,
        )
