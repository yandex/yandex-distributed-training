from typing import ClassVar

import attrs
import torchdata.nodes as tn
import tyro

from ydt_core.data.sample import Sample

from ._base import BatcherConfigBase


@attrs.define(slots=False)
class BatcherByNumberOfSamplesConfig(BatcherConfigBase):
    type: ClassVar = "ByNumberOfSamples"
    number_of_samples: int = tyro.MISSING

    def build_node[SampleT: Sample](
        self, node: tn.BaseNode[SampleT]
    ) -> tn.BaseNode[list[SampleT]]:
        return tn.Batcher(
            node,
            batch_size=self.number_of_samples,
            drop_last=self.drop_last,
        )
