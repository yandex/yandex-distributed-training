# adopted from https://github.com/pytorch/torchtune/blob/main/torchtune/models/llama4/_tokenizer.py

import re
from typing import ClassVar

import attrs

from ._base import TokenizerBase, TokenizerConfigBase
from ._tiktoken import TikTokenTokenizer

O200K_PATTERN = r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"""  # noqa: E501, RUF100


@attrs.define(slots=False)
class Llama4TokenizerConfig(TokenizerConfigBase):
    type: ClassVar = "Llama-4"
    special_tokens: dict[str, int] = attrs.field(
        factory=lambda: {
            "<|begin_of_text|>": 200000,
            "<|end_of_text|>": 200001,
        }
    )
    """Mapping containing special text tokens and their registered token IDs."""

    @special_tokens.validator
    def validate_special_tokens(
        self, attribute: "attrs.Attribute[dict[str, int]]", value: dict[str, int]
    ) -> None:
        """Validate that required special tokens are passed into the tokenizer."""
        for token in (
            "<|begin_of_text|>",
            "<|end_of_text|>",
        ):
            reserve_token = "_reserved_special_token_" in token
            if not reserve_token and token not in value:
                raise ValueError(f"{token} missing from special_tokens")

    def build_map_fn(self) -> "Llama4Tokenizer":
        return Llama4Tokenizer(self)


class Llama4Tokenizer(TokenizerBase):
    """tiktoken tokenizer configured with Llama4 Instruct's special tokens, as described in https://www.llama.com/docs/model-cards-and-prompt-formats/llama4_omni."""

    config: Llama4TokenizerConfig

    def __init__(self, config: Llama4TokenizerConfig):
        super().__init__(config)
        self._tt_model = TikTokenTokenizer(
            path=config.file,
            name="llama4_tiktoken",
            pattern=O200K_PATTERN,
            bos_token_id=config.special_tokens["<|begin_of_text|>"],
            eos_token_id=config.special_tokens["<|end_of_text|>"],
            special_tokens=config.special_tokens,
        )
        # Regex for removing special tokens from the decoded string
        self._special_token_regex = re.compile(r"<\|.*?\|>")
        self._special_token_header_regex = re.compile(
            r"<\|header_start\|>.*?<\|header_end\|>\n\n"
        )

    def _remove_special_tokens(self, text: str) -> str:
        """Remove special tokens from the decoded string."""
        # First remove the headers, then the remaining special tokens
        return self._special_token_regex.sub(
            "", self._special_token_header_regex.sub("", text)
        )

    @property
    def bos_token_id(self) -> int:
        return self._tt_model.bos_token_id

    @property
    def eos_token_id(self) -> int:
        return self._tt_model.eos_token_id

    @property
    def vocab_size(self) -> int:
        return self._tt_model.vocab_size

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens
        return self._tt_model.encode(
            text=text, add_bos=self.config.add_bos, add_eos=self.config.add_eos
        )

    def decode(
        self,
        token_ids: list[int],
        truncate_at_eos: bool = True,
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode a list of token ids into a string.

        Args:
            token_ids (list[int]): The list of token ids.
            truncate_at_eos (bool): Whether to truncate the string at the end of
                sequence token. Default is True.
            skip_special_tokens (bool): Whether to show or skip special tokens in the decoded string.
                Default is True.

        Returns:
            str: The decoded string.
        """
        # We will remove special tokens manually via regex on the decoded string.
        # This is because removing all special tokens does not remove the role and
        # whitespace added from the special tokens, i.e., the "user" and "\n\n" in
        # "<|start_header_id|>user<|end_header_id|>\n\n"
        decoded_string = self._tt_model.decode(
            token_ids=token_ids,
            truncate_at_eos=truncate_at_eos,
        )
        return (
            self._remove_special_tokens(decoded_string)
            if skip_special_tokens
            else decoded_string
        )

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return self._tt_model.convert_tokens_to_ids(tokens)
