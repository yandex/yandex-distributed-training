from collections.abc import Callable

from ydt_core.compile import CompileConfig
from ydt_core.data.batch import Batch
from ydt_core.trainer import TrainerConfigBase

from .entrypoint import EntrypointCli


class TrainerCli[BatchT: Batch, CompileConfigT: CompileConfig](
    EntrypointCli[TrainerConfigBase[BatchT, CompileConfigT]]
):
    def _call_config_callable(self, callable_: Callable[[], bool]) -> bool:
        return callable_()
