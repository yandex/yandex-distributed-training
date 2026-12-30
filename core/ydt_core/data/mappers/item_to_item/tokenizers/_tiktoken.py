# adopted from https://github.com/pytorch/torchtune/blob/main/torchtune/modules/transforms/tokenizers/_tiktoken.py

from collections.abc import Iterator

from tiktoken import Encoding
from tiktoken.load import load_tiktoken_bpe

from ydt_core.resources import InputFile, local_file

from ._base import TokenizerBase

# Constants controlling encode logic
MAX_ENCODE_CHARS = 400_000
MAX_NO_WHITESPACE_CHARS = 25_000


class TikTokenTokenizer(TokenizerBase):
    """A lightweight wrapper around tiktoken Encoding.

    This class additionally handles breaking up the input text into substrings of a max
    length and splitting up long repetitions to improve encode speed.

    Args:
        path (str): Path to pretrained tokenizer checkpoint file.
        name (str): Name of the tokenizer (used by tiktoken for identification).
        pattern (str): Regex pattern used to split input text into chunks before passing
            to byte-pair encoding.
        bos_token_id (int): beginning-of-sequence token id. This can be present or absent in ``special_tokens``.
        eos_token_id (int): end-of-sequence token id. This can be present or absent in ``special_tokens``.
        special_tokens (dict[str, int]): Mapping of special tokens to their ids.

    Examples:
        >>> tokenizer = TikTokenTokenizer("/path/to/tt_model")
        >>> tokenized_text = tokenizer.encode("Hello world!", add_bos=True, add_eos=True)
        >>> print(tokenized_text)
        [1, 31587, 29644, 102, 2]
    """

    def __init__(
        self,
        path: InputFile,
        name: str,
        pattern: str,
        bos_token_id: int,
        eos_token_id: int,
        special_tokens: dict[str, int],
    ):
        with local_file(path) as fs_path:
            mergeable_ranks = load_tiktoken_bpe(str(fs_path))
        self._tt_model = Encoding(
            name=name,
            pat_str=pattern,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        self._bos_token_id = bos_token_id
        self._eos_token_id = eos_token_id

    @property
    def bos_token_id(self) -> int:
        return self._bos_token_id

    @property
    def eos_token_id(self) -> int:
        return self._eos_token_id

    @property
    def vocab_size(self) -> int:
        return self._tt_model.n_vocab

    def _split_long_repetitions(
        self, s: str, max_consecutive_slice_len: int
    ) -> Iterator[str]:
        """Split the string `s` so that each substring contains no more than `max_consecutive_slice_len` consecutive whitespaces or consecutive non-whitespaces."""
        current_slice_len = 0
        current_slice_is_space = s[0].isspace() if len(s) > 0 else False
        slice_start = 0

        for i in range(len(s)):
            is_now_space = s[i].isspace()

            if current_slice_is_space ^ is_now_space:
                current_slice_len = 1
                current_slice_is_space = is_now_space
            else:
                current_slice_len += 1
                if current_slice_len > max_consecutive_slice_len:
                    yield s[slice_start:i]
                    slice_start = i
                    current_slice_len = 1
        yield s[slice_start:]

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        substrs: list[str] = []
        tokens = []
        if not text:
            return []
        for i in range(0, len(text), MAX_ENCODE_CHARS):
            substr = text[i : i + MAX_ENCODE_CHARS]
            # See https://github.com/openai/tiktoken/issues/195
            sliced_substr = self._split_long_repetitions(
                substr, MAX_NO_WHITESPACE_CHARS
            )
            substrs.extend(sliced_substr)
        for substr in substrs:
            # allowed_special and disallowed_special are used by tiktoken to define
            # how special tokens are encoded. Our setting here is to encode any
            # special token as regular text and prevent tiktoken from raising errors.
            # This means we should only call encode on strings not containing special tokens.
            tokens.extend(
                self._tt_model.encode(
                    substr,
                    allowed_special=set(),
                    disallowed_special=(),
                )
            )
        if add_bos:
            assert self.bos_token_id is not None
            tokens = [self.bos_token_id, *tokens]
        if add_eos:
            tokens = [*tokens, self.eos_token_id]
        return tokens

    def decode(
        self,
        token_ids: list[int],
        truncate_at_eos: bool = True,
    ) -> str:
        if truncate_at_eos and self.eos_token_id in token_ids:
            token_ids = token_ids[: token_ids.index(self.eos_token_id)]
        return self._tt_model.decode(token_ids)

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [self._tt_model.encode_single_token(token) for token in tokens]
