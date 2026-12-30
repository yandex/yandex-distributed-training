import tarfile
import tempfile
from typing import ClassVar, Literal, cast

import attrs
from transformers import AutoTokenizer

from ydt_core.resources import open_binary

from ._base import TokenizerBase, TokenizerConfigBase


@attrs.define(slots=False)
class HFTokenizerConfig(TokenizerConfigBase):
    type: ClassVar = "HF"

    def build_map_fn(self) -> "HFTokenizer":
        return HFTokenizer(self)


@attrs.define(slots=False)
class Qwen35HFTokenizerConfig(HFTokenizerConfig):
    type: ClassVar = "HF-Qwen3.5"
    add_bos: bool = False


@attrs.define(slots=False)
class Qwen38HFTokenizerConfig(HFTokenizerConfig):
    type: ClassVar = "HF-Qwen3.8"
    add_bos: bool = False
    image_token_id: Literal[248056] = 248056
    vocab_size: Literal[248056] = 248056


@attrs.define(slots=False)
class GLM5HFTokenizerConfig(HFTokenizerConfig):
    type: ClassVar = "HF-GLM5"
    add_bos: bool = False


class HFTokenizer(TokenizerBase):
    config: HFTokenizerConfig

    def __init__(self, config: HFTokenizerConfig):
        super().__init__(config)
        with (
            open_binary(config.file) as f,
            tarfile.open(fileobj=f) as tar,
            tempfile.TemporaryDirectory() as dir_path,
        ):
            tar.extractall(dir_path)
            self._tokenizer = AutoTokenizer.from_pretrained(
                dir_path,
                add_bos_token=self.config.add_bos,
                add_eos_token=self.config.add_eos,
            )

    @property
    def bos_token_id(self) -> int | None:
        bos_token_id = (
            self._tokenizer.convert_tokens_to_ids(bos_token)
            if (bos_token := self._tokenizer.special_tokens_map.get("bos_token", None))
            is not None
            else None
        )
        assert isinstance(bos_token_id, int | None)
        return bos_token_id

    @property
    def eos_token_id(self) -> int:
        eos_token_id = self._tokenizer.convert_tokens_to_ids(
            self._tokenizer.special_tokens_map["eos_token"]
        )
        assert isinstance(eos_token_id, int)
        return eos_token_id

    @property
    def vocab_size(self) -> int:
        return len(self._tokenizer)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return cast(
            "list[int]",
            self._tokenizer.encode(text, add_special_tokens=add_special_tokens),
        )

    def decode(self, token_ids: list[int]) -> str:
        return cast("str", self._tokenizer.decode(token_ids))

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return cast("list[int]", self._tokenizer.convert_tokens_to_ids(tokens))
