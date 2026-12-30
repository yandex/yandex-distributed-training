import abc

import attrs
import tyro

from ydt_core.data.item import Item
from ydt_core.data.mappers import MapperConfigProtocol, MapperProtocol
from ydt_core.resources import InputFile


@attrs.define(slots=False)
class TokenizerConfigBase(abc.ABC, MapperConfigProtocol[Item, Item]):
    text_key: str | None = tyro.MISSING
    tokens_key: str = "tokens"
    file: InputFile = attrs.field(kw_only=True)
    """Pretrained tokenizer file or archive."""
    add_bos: bool = True
    add_eos: bool = True
    image_token_id: int | None = None
    vocab_size: int | None = None

    @file.validator
    def validate_file(
        self,
        attribute: "attrs.Attribute[InputFile]",
        value: InputFile,
    ) -> None:
        if not value.exists():
            raise ValueError(f"Tokenizer file {value} does not exist.")

    @abc.abstractmethod
    def build_map_fn(self) -> "TokenizerBase": ...


class TokenizerBase(MapperProtocol[Item, Item]):
    """Abstract token encoding model that implements ``encode`` and ``decode`` methods.

    See :class:`~core.data.transforms.tokenizers.SentencePieceBaseTokenizer` and
    :class:`~core.data.transforms.tokenizers.TikTokenBaseTokenizer` for example implementations of this protocol.
    """

    def __init__(self, config: TokenizerConfigBase):
        self.config = config

    @property
    @abc.abstractmethod
    def bos_token_id(self) -> int | None: ...

    @property
    @abc.abstractmethod
    def eos_token_id(self) -> int: ...

    @property
    def unk_token_id(self) -> int | None:
        return None

    @property
    @abc.abstractmethod
    def vocab_size(self) -> int: ...

    @abc.abstractmethod
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]: ...

    @abc.abstractmethod
    def decode(self, token_ids: list[int]) -> str: ...

    @abc.abstractmethod
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]: ...

    def __call__(self, item: Item) -> Item:
        """Tokenize the "Text" field in the sample."""
        assert self.config.text_key is not None
        text = item[self.config.text_key]
        item[self.config.tokens_key] = self.encode(text)
        if self.config.add_bos:
            item["bos_id"] = self.bos_token_id
        return item
