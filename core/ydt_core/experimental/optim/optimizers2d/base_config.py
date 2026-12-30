"""Base class for 2D matrix optimizer configs."""

import attrs
import torch.nn as nn
import tyro
from torch import Tensor

from .communication_backend import CommunicationBackendConfig, NcclBackendConfig
from .utils import (
    MIN_2D_OPTIMIZER_PARAM_NDIM,
    assert_parent_chain_has_2d_transform_hooks,
    has_2d_optimizer_transform_hooks,
)

__all__ = ["Optimizer2DConfigBase"]


@attrs.define(slots=False)
class Optimizer2DConfigBase:
    """Base for 2D matrix optimizer configs.

    Provides two shared validations that any 2D-matrix optimizer must enforce:

    1. Each parameter passed to the optimizer must be at least 2D (or 3D for
       batched kernels).  Call :meth:`assert_param_ndim` per parameter.

    2. When a module is marked as 2D-optimizer-compatible the full ancestor
       chain must expose ``transform_2d`` / ``reverse_transform_2d`` hooks so
       that composed transforms are applied correctly.  Call
       :meth:`assert_parent_chain_has_transform_hooks` for every such module.
    """

    lr: float = tyro.MISSING

    weight_decay: float = 0.0

    param_name_regex: str = (
        r"^(?!.*(?:norm|tok_embeddings|output|n_gram_embedding\.embedding\.|engram\.conv\.|shared_expert_gate|patch_embedding|positional_encoding))"
        r".*(?:\.weight|\.experts\.\w+_proj)$"
    )
    """Regex (``re.search``) that selects which model parameters go to this
    optimizer when used inside :class:`~ydt_core.optim.paired.PairedOptimizerConfig`.

    The default selects all ``.weight`` tensors, bare 3D MoE expert
    parameters (``experts.up_proj`` / ``gate_proj`` / ``down_proj``), and
    depthwise conv1d weights (``q_conv1d`` / ``k_conv1d`` / ``v_conv1d``),
    except norms, input embeddings (``tok_embeddings``), N-gram embedding
    tables (``engram.n_gram_embedding.embedding``), Engram depthwise
    convolutions (``engram.conv``), and the output projection (``lm_head``).
    Engram projection matrices stay in this optimizer; lookup tables and
    depthwise convolutions are routed to the secondary optimizer.
    """

    communication_backend: CommunicationBackendConfig = attrs.Factory(NcclBackendConfig)

    @staticmethod
    def assert_param_ndim(param: Tensor, name: str = "") -> None:
        assert param.ndim >= MIN_2D_OPTIMIZER_PARAM_NDIM, (
            f"Parameter `{name or '<unknown>'}` has ndim={param.ndim} but a 2D "
            f"optimizer requires ndim >= {MIN_2D_OPTIMIZER_PARAM_NDIM}."
        )

    @staticmethod
    def assert_module_has_transform_hooks(module: nn.Module, name: str = "") -> None:
        assert has_2d_optimizer_transform_hooks(module), (
            f"Module `{name or '<unknown>'}` is marked as 2D-optimizer-compatible "
            "but does not define both `transform_2d` and `reverse_transform_2d`."
        )

    @staticmethod
    def assert_model_has_transform_hooks(model: nn.Module) -> None:
        if not has_2d_optimizer_transform_hooks(model):
            raise ValueError(
                f"Model {type(model).__name__!r} does not define `transform_2d` / "
                "`reverse_transform_2d`. Add these methods to the model before using "
                "a 2D matrix optimizer."
            )

    @staticmethod
    def assert_parent_chain_has_transform_hooks(
        *,
        module_name: str,
        modules_by_name: dict[str, nn.Module],
    ) -> None:
        assert_parent_chain_has_2d_transform_hooks(
            module_name=module_name,
            modules_by_name=modules_by_name,
        )
