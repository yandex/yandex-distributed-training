# adopted from https://github.com/pytorch/torchtune/blob/main/torchtune/modules/transforms/tokenizers/_sentencepiece.py
from typing import ClassVar, cast

import attrs
from sentencepiece import SentencePieceProcessor

from ydt_core.resources import local_file

from ._base import TokenizerBase, TokenizerConfigBase


@attrs.define(slots=False)
class SentencePieceTokenizerConfig(TokenizerConfigBase):
    type: ClassVar = "SentencePiece"

    def build_map_fn(self) -> "SentencePieceTokenizer":
        return SentencePieceTokenizer(self)


class SentencePieceTokenizer(TokenizerBase):
    config: SentencePieceTokenizerConfig

    def __init__(self, config: SentencePieceTokenizerConfig):
        super().__init__(config)
        self._spm_model = SentencePieceProcessor()
        with local_file(config.file) as fs_path:
            self._spm_model.load(str(fs_path))

    @property
    def bos_token_id(self) -> int:
        return cast("int", self._spm_model.bos_id())

    @property
    def eos_token_id(self) -> int:
        return cast("int", self._spm_model.eos_id())

    @property
    def vocab_size(self) -> int:
        return cast("int", self._spm_model.vocab_size())

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens
        return cast(
            "list[int]",
            self._spm_model.encode(
                text,
                add_bos=self.config.add_bos,
                add_eos=self.config.add_eos,
                out_type=int,
            ),
        )

    def decode(self, token_ids: list[int]) -> str:
        return cast("str", self._spm_model.decode(token_ids))

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [self._spm_model.PieceToId(token) for token in tokens]
