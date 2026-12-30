import pathlib
from collections.abc import Callable
from functools import partial
from typing import Literal

import attrs
import torch
import tyro

from ydt_core.distributed.init import init_distributed, set_determinism
from ydt_core.dtype import TORCH_DTYPE_MAP
from ydt_core.nn.models import LanguageModelConfigRegistry
from ydt_core.nn.models.language_model import LanguageModel
from ydt_core.yt import YTConfig, YTPath

from .convert import save_consolidated_model_checkpoint


@attrs.define(slots=False)
class GenerateSeedCheckpointConfig:
    model: LanguageModelConfigRegistry = tyro.constructors.MISSING_NONPROP
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    seed: int | None = None
    save_dir: pathlib.Path | YTPath = tyro.constructors.MISSING_NONPROP
    distributed: bool = False
    yt_config: YTConfig = attrs.field(factory=YTConfig)

    def build_callable(self) -> Callable[[], None]:
        return partial(generate_seed_checkpoint, config=self)


@torch.no_grad()
def _initialize_seed_model(model: LanguageModel, *, rank: int, world_size: int) -> None:
    module_fqn_to_module = dict(model.named_modules())
    for module_fqn, index in model.module_fqn_to_index_mapping.items():
        if index % world_size != rank:
            continue
        module = module_fqn_to_module[module_fqn]
        has_direct_state = (
            next(module.parameters(recurse=False), None) is not None
            or next(module.buffers(recurse=False), None) is not None
        )
        if not has_direct_state:
            continue
        module.to_empty(device="cpu", recurse=False)
    model.init_weights()


@torch.inference_mode()
def generate_seed_checkpoint(*, config: GenerateSeedCheckpointConfig) -> None:
    save_dir = (
        attrs.evolve(config.save_dir, yt_config=config.yt_config)
        if isinstance(config.save_dir, YTPath) and config.yt_config is not None
        else config.save_dir
    )
    if config.distributed:
        init_distributed()
    with set_determinism(seed=config.seed):
        with torch.device("meta"):
            model = config.model.build_module().to(TORCH_DTYPE_MAP[config.dtype])
        if torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
            world_size = torch.distributed.get_world_size()
        else:
            rank, world_size = 0, 1
        _initialize_seed_model(model, rank=rank, world_size=world_size)
        save_consolidated_model_checkpoint(
            model,
            save_dir=save_dir,
            dtype=config.dtype,
        )
