# flake8: noqa: F722
import copy
import itertools
from typing import Any, ClassVar, cast

import attrs
import torch
from jaxtyping import Float
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.configuration_utils import PreTrainedConfig

from ydt_core.data.batch import LMBatchBase
from ydt_core.data.sample import LMSample

from ._base import HFLanguageModelBase, HFLanguageModelConfigBase

ALICEAI_HF_REPOSITORY = "yandex/AliceAI-Foundation-80B-A3B-Base"


# Adapted from yandex/AliceAI-Foundation-80B-A3B-Base (Apache-2.0),
# revision 84105ba3dc09f9e8141e69b74761af9a4d848f48/configuration_alice_ai.py.
class AliceAIConfig(PreTrainedConfig):  # type: ignore[no-untyped-call]
    model_type = "alice_ai"

    def __init__(
        self,
        vocab_size: int = 129024,
        hidden_size: int = 2048,
        num_hidden_layers: int = 48,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 2,
        head_dim: int = 256,
        linear_num_key_heads: int = 32,
        linear_num_value_heads: int = 32,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 128,
        linear_conv_kernel_dim: int = 4,
        num_experts: int = 512,
        num_experts_per_tok: int = 10,
        moe_intermediate_size: int = 512,
        shared_expert_intermediate_size: int = 512,
        block_attn_res_block_size: int = 4,
        router_score_function: str = "sigmoid",
        router_bias_correction: bool = False,
        kda_allow_negative_eigenvalues: bool = False,
        max_position_embeddings: int = 262144,
        rope_theta: float = 1_000_000.0,
        partial_rotary_factor: float = 0.25,
        rms_norm_eps: float = 1e-6,
        hidden_act: str = "silu",
        initializer_range: float = 0.02,
        attention_dropout: float = 0.0,
        use_cache: bool = True,
        output_router_logits: bool = False,
        layer_types: list[str] | None = None,
        tie_word_embeddings: bool = False,
        pad_token_id: int | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | list[int] | None = None,
        **kwargs: Any,
    ) -> None:
        if layer_types is None:
            layer_types = [
                "full_attention" if (layer_idx + 1) % 4 == 0 else "linear_attention"
                for layer_idx in range(num_hidden_layers)
            ]
        # Transformers accepts extra kwargs at runtime via its strict wrapper.
        super().__init__(  # type: ignore[call-arg]
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.block_attn_res_block_size = block_attn_res_block_size
        self.router_score_function = router_score_function
        self.router_bias_correction = router_bias_correction
        self.kda_allow_negative_eigenvalues = kda_allow_negative_eigenvalues
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.partial_rotary_factor = partial_rotary_factor
        self.rms_norm_eps = rms_norm_eps
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.attention_dropout = attention_dropout
        self.use_cache = use_cache
        self.output_router_logits = output_router_logits
        self.layer_types = layer_types
        self.number_of_conv_states = 3
        self._validate_fields()

    def _validate_fields(self) -> None:
        if self.block_attn_res_block_size <= 0:
            raise ValueError("block_attn_res_block_size must be positive")
        if self.linear_conv_kernel_dim < 2:  # noqa: PLR2004
            raise ValueError("linear_conv_kernel_dim must be at least 2")
        if self.router_score_function != "sigmoid":
            raise ValueError("This architecture requires sigmoid routing")
        if not 0 < self.num_experts_per_tok <= self.num_experts:
            raise ValueError("num_experts_per_tok must be between 1 and num_experts")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if self.linear_num_value_heads % self.linear_num_key_heads != 0:
            raise ValueError(
                "linear_num_value_heads must be divisible by linear_num_key_heads"
            )
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must contain one entry per hidden layer")
        unknown = set(self.layer_types) - {"linear_attention", "full_attention"}
        if unknown:
            raise ValueError(f"Unsupported layer types: {sorted(unknown)}")


@attrs.define(slots=False)
class AliceAIHFLanguageModelConfig(HFLanguageModelConfigBase["AliceAIHFLanguageModel"]):
    type: ClassVar = "HF-AliceAI"

    def build_module(self) -> "AliceAIHFLanguageModel":
        return AliceAIHFLanguageModel(self)


def _debug_config_dict() -> dict[str, Any]:
    return AliceAIConfig(
        hidden_size=256,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=1,
        linear_num_key_heads=8,
        linear_num_value_heads=8,
        num_experts=32,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        block_attn_res_block_size=2,
        use_cache=False,
        mtp_num_hidden_layers=0,
    ).to_dict()


@attrs.define(slots=False)
class AliceAIDebugHFLanguageModelConfig(AliceAIHFLanguageModelConfig):
    type: ClassVar = "HF-AliceAI-debug"
    config_dict: dict[str, Any] = attrs.field(factory=_debug_config_dict)


class AliceAIHFLanguageModel(HFLanguageModelBase):
    """HF reference with independent packed sequences and full training logits."""

    def __init__(self, config: AliceAIHFLanguageModelConfig) -> None:
        super().__init__(config=config)
        template = AutoConfig.from_pretrained(
            ALICEAI_HF_REPOSITORY,
            trust_remote_code=True,
        )
        config_dict = copy.deepcopy(template.to_dict())
        config_dict.update(copy.deepcopy(config.config_dict))
        config_dict.update(
            auto_map=copy.deepcopy(template.auto_map),
            _name_or_path=ALICEAI_HF_REPOSITORY,
            use_cache=False,
            mtp_num_hidden_layers=0,
        )
        remote_config = type(template).from_dict(config_dict)
        self.hf_model = AutoModelForCausalLM.from_config(  # type: ignore[no-untyped-call]
            remote_config,
            trust_remote_code=True,
            attn_implementation="eager",
        )

    def forward(
        self,
        batch: LMBatchBase[LMSample],
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del loss_scale_factor
        if kwargs.pop("use_cache", False):
            raise ValueError("AliceAI reference does not support a generation cache")
        if kwargs.pop("past_key_values", None) is not None:
            raise ValueError("AliceAI reference does not accept past state")
        if kwargs.pop("logits_to_keep", 0) != 0:
            raise ValueError("AliceAI reference requires full logits")
        forbidden = {
            "input_ids",
            "inputs_embeds",
            "position_ids",
            "attention_mask",
            "cache_position",
            "cu_seq_lens_q",
            "cu_seq_lens_k",
            "max_length_q",
            "max_length_k",
        }
        if forbidden.intersection(kwargs):
            raise ValueError("AliceAI reference inputs are defined by the packed batch")
        boundaries = batch.sequence_data.offsets_cpu.tolist()
        logits = []
        # The remote KDA implementation has no packed-sequence offsets.
        for start, end in itertools.pairwise(boundaries):
            if start == end:
                continue
            output = self.hf_model(
                input_ids=batch.input_ids[start:end].unsqueeze(0),
                position_ids=batch.position_indices[start:end].unsqueeze(0),
                use_cache=False,
                **kwargs,
            )
            logits.append(cast("torch.Tensor", output.logits).squeeze(0))
        return torch.cat(logits, dim=0)
