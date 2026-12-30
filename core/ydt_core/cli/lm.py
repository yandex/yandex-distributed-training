import sys

from ydt_core.checkpoint.convert import LMConvertModelCheckpointConfig
from ydt_core.checkpoint.seed_checkpoint import GenerateSeedCheckpointConfig
from ydt_core.trainer.lm import LMTrainerConfig

from . import parse_command
from .entrypoint import EntrypointCli
from .pp_meta_run import PPMetaRunCli
from .trainer import TrainerCli


def main() -> None:
    command, args = parse_command(
        [
            "train",
            "pp-meta-run",
            "convert-model-checkpoint",
            "generate-seed-checkpoint",
        ],
        sys.argv[1:],
    )
    if command == "train":
        TrainerCli(
            entrypoint="ydt-lm",
            entrypoint_args=("train",),
            config_cls=LMTrainerConfig,
        )(args)
    elif command == "pp-meta-run":
        PPMetaRunCli(
            entrypoint="ydt-lm",
            entrypoint_args=("pp-meta-run",),
            config_cls=LMTrainerConfig,
        )(args)
    elif command == "convert-model-checkpoint":
        EntrypointCli(
            entrypoint="ydt-lm",
            entrypoint_args=("convert-model-checkpoint",),
            config_cls=LMConvertModelCheckpointConfig,
        )(args)
    elif command == "generate-seed-checkpoint":
        EntrypointCli(
            entrypoint="ydt-lm",
            entrypoint_args=("generate-seed-checkpoint",),
            config_cls=GenerateSeedCheckpointConfig,
        )(args)


if __name__ == "__main__":
    main()
