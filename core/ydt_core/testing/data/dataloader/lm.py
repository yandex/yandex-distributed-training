import attrs
import tyro

from ydt_core.data.batchers import BatcherConfig
from ydt_core.data.batchers.by_total_size_of_samples_with_split import (
    BatcherByTotalSizeOfSamplesWithSplitConfig,
)
from ydt_core.data.dataloader import fill_dataset_yt_config
from ydt_core.data.dataloader.lm import (
    TokenizerItemToLMSampleMapperConfig,
    TokenizerLMDataLoaderConfig,
    fill_item_to_sample_mapper_defaults,
    fill_tokenizer_defaults,
)
from ydt_core.data.dataset import DatasetConfig
from ydt_core.data.mappers.item_to_item.tokenizers import TokenizerConfigRegistry


@attrs.define(slots=False)
class TestLMDataLoaderConfig(TokenizerLMDataLoaderConfig):
    yt_config: None = None
    dataset: DatasetConfig = attrs.field(
        factory=DatasetConfig,
        converter=attrs.Converter(fill_dataset_yt_config, takes_self=True),  # type: ignore[misc, call-overload]
    )
    text_key: str = "text"
    tokenizer: tyro.conf.Suppress[TokenizerConfigRegistry] = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_tokenizer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    item_to_sample_mapper: TokenizerItemToLMSampleMapperConfig = attrs.field(
        factory=lambda: TokenizerItemToLMSampleMapperConfig(tokens_key="tokens"),
        converter=attrs.Converter(  # type: ignore[misc, call-overload]
            fill_item_to_sample_mapper_defaults, takes_self=True
        ),
    )
    batcher: BatcherConfig = attrs.field(
        factory=lambda: BatcherByTotalSizeOfSamplesWithSplitConfig(
            total_sample_size=512
        )
    )
