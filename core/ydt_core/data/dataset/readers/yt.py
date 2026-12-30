from typing import ClassVar

import attrs
import torchdata.nodes as tn

from ydt_core.data.dataset.source import Source
from ydt_core.data.item import YDT_INDEX_KEY, Item
from ydt_core.yt import YTTablePath

from ._base import YTTableReaderConfigBase


class YTTableReader:
    def __init__(self, table: YTTablePath):
        config = table.resolved_config
        self.table = attrs.evolve(
            table,
            yt_config=(
                attrs.evolve(config, enable_read_parallel=False)
                if config is not None
                else None
            ),
        )

    def __call__(self, row_indices: list[int]) -> list[Item]:
        start_index = row_indices[0]
        end_index = row_indices[-1] + 1
        if row_indices != list(range(start_index, end_index)):
            raise RuntimeError(
                "Reader doesn't support non-contiguous reads yet"
                ", but got a non-contiguous batch of row indices."
            )
        rows = [
            {key.decode(): value for key, value in row.items()}
            for row in self.table.read_table(
                start_index=start_index, end_index=end_index
            )
        ]
        assert all(YDT_INDEX_KEY not in row for row in rows)
        return [
            {**row, YDT_INDEX_KEY: index}
            for index, row in enumerate(rows, start=start_index)
        ]


@attrs.define(slots=False)
class YTReaderConfig(YTTableReaderConfigBase):
    type: ClassVar = "YTReader"
    num_workers_per_table: int = 1

    def build_source_reader_node_from_index_node(
        self, index_node: tn.BaseNode[int], source: Source
    ) -> tn.BaseNode[Item]:
        if not isinstance(source, YTTablePath):
            raise ValueError("YTReader only supports YTTablePath sources.")
        node = tn.Batcher(index_node, batch_size=self.chunk_size, drop_last=False)
        node = tn.ParallelMapper(
            node,
            map_fn=YTTableReader(source),
            num_workers=self.num_workers_per_table,
            method="process",
            multiprocessing_context="spawn",
        )
        return tn.Unbatcher(node)
