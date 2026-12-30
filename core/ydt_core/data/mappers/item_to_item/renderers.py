import abc
import tarfile
import tempfile
from typing import ClassVar

import attrs
import cattrs
import renderers.glm5
import renderers.qwen38
import tyro
from cattrs.strategies import configure_tagged_union
from transformers import AutoProcessor

from ydt_core.data.item import Item
from ydt_core.data.mappers import MapperConfigProtocol, MapperProtocol
from ydt_core.nn.modules import replace_if_missing
from ydt_core.resources import open_binary

from .tokenizers import TokenizerConfigBase, TokenizerConfigRegistry


def fill_tokenizer_defaults[ConfigT: TokenizerConfigBase](
    tokenizer: ConfigT,
    self: "RendererConfigBase",
) -> ConfigT:
    return replace_if_missing(tokenizer, text_key=None)


@attrs.define(slots=False)
class RendererConfigBase(abc.ABC, MapperConfigProtocol[Item, Item]):
    messages_key: str = tyro.MISSING
    tokens_key: str = tyro.MISSING
    loss_mask_key: str = tyro.MISSING
    multi_modal_data_key: str | None = tyro.MISSING
    tools_key: str = "tools"
    # When enabled, messages are not trainable by default;
    # only extra_info.is_train=True enables training.
    use_extra_info_is_train: bool = tyro.MISSING
    tokenizer: TokenizerConfigRegistry = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_tokenizer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @property
    def extra_keys_to_decode(self) -> list[str]:
        return [self.tools_key]

    @abc.abstractmethod
    def build_map_fn(self) -> "RendererBase": ...


class RendererBase(MapperProtocol[Item, Item]):
    _renderer: renderers.Renderer

    def __init__(self, config: RendererConfigBase):
        self.config = config

    def _get_renderer(self, item: Item) -> renderers.Renderer:
        return self._renderer

    def _get_message_training_flags(self, messages: list[Item]) -> dict[int, bool]:
        training_flags: dict[int, bool] = {}
        for message in messages:
            is_train = message.get("extra_info", {}).get("is_train", False)
            if message["role"] == "user" and is_train:
                raise ValueError(
                    "User messages must not be trainable (extra_info.is_train=True)"
                )
            training_flags[id(message)] = is_train
        return training_flags

    def __call__(self, item: Item) -> Item:
        messages = item[self.config.messages_key]
        is_trainable = None
        if self.config.use_extra_info_is_train:
            # A token contributes to loss only when both sampled_mask (model-output
            # tokens; False for user/tool text) and role_to_mask (is_train) are True.
            is_trainable = self._get_message_training_flags(messages)
        sample = renderers.build_training_sample(
            self._get_renderer(item),
            messages,
            tools=item.get(self.config.tools_key),
            role_to_mask=(
                (lambda message: is_trainable[id(message)])
                if is_trainable is not None
                else None
            ),
            ensure_final_stop=True,
        )
        return {
            **item,
            self.config.tokens_key: sample.token_ids,
            self.config.loss_mask_key: sample.loss_mask,
            **(
                {
                    self.config.multi_modal_data_key: sample.multi_modal_data,
                }
                if self.config.multi_modal_data_key is not None
                else {}
            ),
        }


@attrs.define(slots=False)
class Qwen38RendererConfig(RendererConfigBase):
    type: ClassVar[str] = "Qwen3.8"
    reasoning_effort_key: str = "reasoning_effort"

    @property
    def extra_keys_to_decode(self) -> list[str]:
        return [*super().extra_keys_to_decode, self.reasoning_effort_key]

    def build_map_fn(self) -> "Qwen38Renderer":
        return Qwen38Renderer(self)


class Qwen38Renderer(RendererBase):
    config: Qwen38RendererConfig
    _renderers_by_effort: dict[str, renderers.qwen38.Qwen38Renderer]

    def __init__(self, config: Qwen38RendererConfig):
        super().__init__(config)
        with (
            open_binary(config.tokenizer.file) as f,
            tarfile.open(fileobj=f) as tar,
            tempfile.TemporaryDirectory() as dir_path,
        ):
            tar.extractall(dir_path)
            processor = AutoProcessor.from_pretrained(dir_path)  # type: ignore[no-untyped-call]
        tokenizer = config.tokenizer.build_map_fn()
        self._renderers_by_effort = {}
        for reasoning_effort in ("low", "medium", "xhigh"):
            self._renderers_by_effort[reasoning_effort] = (
                renderers.qwen38.Qwen38Renderer(
                    tokenizer,
                    config=renderers.Qwen38RendererConfig(
                        reasoning_effort=reasoning_effort
                    ),
                    processor=processor,
                )
            )

    def _get_renderer(self, item: Item) -> renderers.qwen38.Qwen38Renderer:
        reasoning_effort = item.get(self.config.reasoning_effort_key)
        if reasoning_effort is None:
            reasoning_effort = "xhigh"
        if (
            not isinstance(reasoning_effort, str)
            or reasoning_effort not in self._renderers_by_effort
        ):
            raise ValueError(
                f"Unsupported reasoning_effort: {reasoning_effort!r}; "
                "expected low, medium, or xhigh"
            )
        return self._renderers_by_effort[reasoning_effort]


@attrs.define(slots=False)
class GLM5RendererConfig(RendererConfigBase):
    type: ClassVar[str] = "GLM5"

    def build_map_fn(self) -> "GLM5Renderer":
        return GLM5Renderer(self)


class GLM5Renderer(RendererBase):
    def __init__(self, config: GLM5RendererConfig):
        super().__init__(config)
        self._renderer = renderers.glm5.GLM5Renderer(config.tokenizer.build_map_fn())
        # TODO: The token ending an assistant reply must use that reply's is_train.
        # Currently it uses is_train from the next user/tool message.
        # See https://github.com/PrimeIntellect-ai/renderers/blob/9b47901de1eab70cedf8aeedf21408ac98785d30/renderers/glm5.py#L222-L248


type RendererConfigRegistry = Qwen38RendererConfig | GLM5RendererConfig

configure_tagged_union(
    RendererConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)
