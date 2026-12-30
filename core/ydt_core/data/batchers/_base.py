import abc

import attrs
import torchdata.nodes as tn

from ydt_core.data.sample import Sample


@attrs.define(slots=False)
class BatcherConfigBase(abc.ABC):
    drop_last: bool = True

    @abc.abstractmethod
    def build_node[SampleT: Sample](
        self, node: tn.BaseNode[SampleT]
    ) -> tn.BaseNode[list[SampleT]]: ...
