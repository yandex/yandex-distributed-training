import sys

import attrs
import tyro

from ydt_core.checkpoint.convert import ConvertModelCheckpointConfigBase
from ydt_core.cli import parse_command
from ydt_core.cli.entrypoint import EntrypointCli
from ydt_core.cli.pp_meta_run import PPMetaRunCli
from ydt_core.cli.trainer import TrainerCli
from ydt_core.model.vlm import (
    VLMTrainModelConfigRegistry,
    VLMTrainModelOptimizationsConfig,
)
from ydt_core.trainer.vlm import VLMTrainerConfig


@attrs.define(slots=False)
class ConvertVLMModelCheckpointConfig(ConvertModelCheckpointConfigBase):
    model: VLMTrainModelConfigRegistry = tyro.constructors.MISSING_NONPROP
    optimizations: VLMTrainModelOptimizationsConfig | None = None


def main() -> None:
    command, args = parse_command(
        ["train", "pp-meta-run", "convert-model-checkpoint"], sys.argv[1:]
    )
    if command == "train":
        TrainerCli(
            entrypoint="ydt-vlm",
            entrypoint_args=("train",),
            config_cls=VLMTrainerConfig,
        )(args)
    elif command == "pp-meta-run":
        PPMetaRunCli(
            entrypoint="ydt-vlm",
            entrypoint_args=("pp-meta-run",),
            config_cls=VLMTrainerConfig,
        )(args)
    elif command == "convert-model-checkpoint":
        EntrypointCli(
            entrypoint="ydt-vlm",
            entrypoint_args=("convert-model-checkpoint",),
            config_cls=ConvertVLMModelCheckpointConfig,
        )(args)


if __name__ == "__main__":
    main()
