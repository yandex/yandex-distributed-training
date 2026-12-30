import abc
from collections.abc import Iterable, Mapping
from typing import Any, Protocol, Self

from transformers.configuration_utils import PreTrainedConfig


class HFConfigConvertible[HFConfigT: PreTrainedConfig](Protocol):
    """A YDT config that can be converted from and to a canonical HF config."""

    @classmethod
    @abc.abstractmethod
    def from_hf_config(cls, hf_config: HFConfigT, /) -> Self: ...

    @abc.abstractmethod
    def to_hf_config(self, /) -> HFConfigT: ...


def check_common_hf_import_constraints(
    *,
    model_name: str,
    hidden_act: str | None,
    attention_dropout: float | None,
    tie_word_embeddings: bool | None,
) -> None:
    if hidden_act != "silu":
        raise ValueError(f"{model_name} YDT model only supports hidden_act='silu'")
    if attention_dropout != 0.0:
        raise ValueError(f"{model_name} YDT model does not support attention dropout")
    if tie_word_embeddings:
        raise ValueError(
            f"{model_name} YDT model does not support tied word embeddings"
        )


def require_default_rope_parameters(
    rope_parameters: Mapping[str, Any] | None, *, model_name: str
) -> Mapping[str, Any]:
    if rope_parameters is None:
        raise ValueError(f"{model_name} HF config must define rope_parameters")
    if rope_parameters.get("rope_type") != "default":
        raise ValueError(f"{model_name} YDT model only supports rope_type='default'")
    return rope_parameters


def hf_layer_types_to_ydt_full_attention_layers(
    layer_types: Iterable[str] | None, *, num_layers: int
) -> list[int]:
    if layer_types is None:
        raise ValueError("HF config must define layer_types")
    layer_types = list(layer_types)
    if len(layer_types) != num_layers:
        raise ValueError(f"Expected {num_layers} layer types, got {len(layer_types)}")
    unsupported = set(layer_types) - {"full_attention", "linear_attention"}
    if unsupported:
        raise ValueError(f"Unsupported attention layer types: {sorted(unsupported)}")

    return [
        layer_index
        for layer_index, layer_type in enumerate(layer_types)
        if layer_type == "full_attention"
    ]


def ydt_full_attention_layers_to_hf_layer_types(
    *, num_layers: int, full_attention_layers: Iterable[int]
) -> list[str]:
    full_attention_layer_set = set(full_attention_layers)
    return [
        "full_attention"
        if layer_index in full_attention_layer_set
        else "linear_attention"
        for layer_index in range(num_layers)
    ]
