import functools
from collections.abc import Mapping

import attrs
import torchdata.nodes as tn
import tyro

from ydt_core.data.item import YDT_SOURCE_INDEX_KEY, YDT_SOURCE_TAGS_KEY, Item
from ydt_core.yt import YTTablePath

from .readers import (
    MultiSourceReaderConfigProtocol,
    ReaderConfigRegistry,
    SingleSourceReaderConfigProtocol,
)
from .readers.hf import HFDatasetReaderConfig
from .readers.json import JsonLinesReaderConfig
from .readers.yt import YTReaderConfig
from .source import HFDataset, JsonLinesFile, Source, SourceWithWeight


@attrs.define(slots=False)
class DatasetConfig:
    sources_with_weights: list[SourceWithWeight] = attrs.field(
        default=tyro.constructors.MISSING_NONPROP
    )

    @sources_with_weights.validator
    def validate_sources_with_weights(
        self,
        attribute: "attrs.Attribute[list[SourceWithWeight]]",
        value: list[SourceWithWeight],
    ) -> None:
        if value is tyro.constructors.MISSING_NONPROP:
            return
        tag_to_source_with_weight: dict[str, SourceWithWeight] = {}
        for source_with_weight in value:
            if (tag := source_with_weight.tag) in tag_to_source_with_weight:
                raise AssertionError(
                    f"Duplicate source tag {tag} for"
                    f" sources {source_with_weight} and {tag_to_source_with_weight[tag]}."
                )
            tag_to_source_with_weight[tag] = source_with_weight

    @property
    def source_tags(self) -> list[str]:
        return [
            source_with_weight.tag for source_with_weight in self.sources_with_weights
        ]

    reader: ReaderConfigRegistry = attrs.field(factory=YTReaderConfig)

    def build_node(
        self, rank: int | None = None, world_size: int | None = None
    ) -> tn.BaseNode[Item]:
        if isinstance(self.reader, MultiSourceReaderConfigProtocol):
            return self.reader.build_reader_node(
                self.sources_with_weights, rank=rank, world_size=world_size
            )
        else:
            assert isinstance(self.reader, SingleSourceReaderConfigProtocol)
            return _build_multi_source_reader_node(
                sources_with_weights=self.sources_with_weights,
                source_type_to_reader_config={
                    YTTablePath: self.reader,
                    JsonLinesFile: JsonLinesReaderConfig(),
                    HFDataset: HFDatasetReaderConfig(),
                },
                rank=rank,
                world_size=world_size,
            )


def _build_multi_source_reader_node(
    sources_with_weights: list[SourceWithWeight],
    source_type_to_reader_config: Mapping[
        type[Source], SingleSourceReaderConfigProtocol
    ],
    rank: int | None = None,
    world_size: int | None = None,
) -> tn.MultiNodeWeightedSampler[Item]:
    source_tags = [source_with_name.tag for source_with_name in sources_with_weights]
    source_tag_to_table_reader = {
        source_with_weight.tag: tn.Mapper(
            source_type_to_reader_config[
                type(source_with_weight.source)
            ].build_source_reader_node(
                source=source_with_weight.source, rank=rank, world_size=world_size
            ),
            map_fn=functools.partial(
                lambda source_index, item: {
                    **item,
                    YDT_SOURCE_INDEX_KEY: source_index,
                    YDT_SOURCE_TAGS_KEY: source_tags,
                },
                source_index,
            ),
        )
        for source_index, source_with_weight in enumerate(sources_with_weights)
    }
    source_tag_to_weight = {
        source_with_weight.tag: source_with_weight.weight
        for source_with_weight in sources_with_weights
    }
    return tn.MultiNodeWeightedSampler(
        source_nodes=source_tag_to_table_reader,
        weights=source_tag_to_weight,
        stop_criteria=tn.StopCriteria.CYCLE_FOREVER,
        rank=rank,
        world_size=world_size,
    )
