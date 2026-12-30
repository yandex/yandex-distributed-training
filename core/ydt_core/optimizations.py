import logging
import re
from typing import Generic, Literal, TypeVar

import attrs
import torch
import torch.nn as nn

from ydt_core.amp import AutomaticMixedPrecisionConfig
from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.device import is_blackwell
from ydt_core.distributed import ParallelismConfig
from ydt_core.distributed.activation_checkpointing import ActivationCheckpointingConfig
from ydt_core.distributed.expert_parallel import AllGatherEPConfig, HybridEPConfig
from ydt_core.distributed.fsdp import FakeFSDPConfig, YaFSDPConfig
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.dtype import TORCH_DTYPE_MAP
from ydt_core.experimental.sonic_moe import SonicMoEConfig
from ydt_core.fp8 import Float8Config, Float8Module
from ydt_core.nn.modules.attention.delta_rule import (
    FLAGatedDeltaRule,
    FlashQLAGatedDeltaRule,
    GatedDeltaRuleBase,
)
from ydt_core.nn.modules.attention.gdn import GatedDeltaNet
from ydt_core.nn.modules.attention.gqa import GroupedQueryAttention
from ydt_core.nn.modules.attention.sdpa import (
    CompiledGroupedSDPA,
    Flash2SDPA,
    Flash3SDPA,
    Flash4SDPA,
    FlexSDPA,
    SDPABase,
    TorchSDPA,
    VarlenSDPA,
)
from ydt_core.nn.modules.attention.sparse_attention.attention import (
    SparseAttentionBase,
)
from ydt_core.nn.modules.attention.sparse_attention.gqsa import (
    GroupedQuerySparseAttention,
)
from ydt_core.nn.modules.attention.sparse_attention.indexer import LightningIndexer
from ydt_core.nn.modules.attention.sparse_attention.indexer_scorer_impl import (
    CuTeIndexerScorer,
    IndexerScorerImplBase,
    TorchIndexerScorer,
    TritonIndexerScorer,
)
from ydt_core.nn.modules.attention.sparse_attention.indexer_topk_impl import (
    CuDNNIndexerTopKImpl,
    CuTeIndexerTopKImpl,
    FlashInferIndexerTopKImpl,
    IndexerTopKImplBase,
    TorchIndexerTopKImpl,
)
from ydt_core.nn.modules.attention.sparse_attention.sparse_sdpa import (
    CuTeSparseSDPA,
    SparseSDPABase,
    TorchSparseSDPA,
    TritonSparseSDPA,
)
from ydt_core.nn.modules.moe import DefaultMoEConfig, MoEImplConfig
from ydt_core.nn.modules.moe.experts import MoEMLP
from ydt_core.nn.modules.moe.permute import (
    BasePermute,
    TorchPermute,
    TransformerEngineIndexPermute,
    TransformerEnginePermute,
)
from ydt_core.nn.modules.norm import (
    LigerRMSNorm,
    RMSNorm,
    RMSNormImplBase,
    TorchRMSNorm,
    apply_norm_dtype,
)
from ydt_core.nn.modules.residual.single_pass_mhc._common import MHCModule
from ydt_core.nn.modules.residual.single_pass_mhc.impl import (
    TileLangMHCImpl,
    TorchMHCImpl,
)

logger = logging.getLogger(__name__)

CompileConfigT_co = TypeVar("CompileConfigT_co", bound=CompileConfig, covariant=True)

type PermuteImpl = Literal["torch", "transformer-engine", "transformer-engine-index"]


@attrs.define(slots=False)
class OptimizationsConfig(Generic[CompileConfigT_co]):  # noqa: UP046
    parallelism: ParallelismConfig | None = None
    activation_checkpointing: ActivationCheckpointingConfig | None = attrs.field(
        default=None
    )
    compile: CompileConfigT_co | None = None
    rms_norm_impl: Literal["torch", "liger"] = "torch"
    norm_dtype: Literal["float32"] | None = attrs.field(default=None)
    sdpa_impl: Literal[
        "torch", "varlen", "flash-2", "flash-3", "flash-4", "flex", "compiled-grouped"
    ] = attrs.field(default="torch")
    sparse_sdpa_impl: Literal["torch", "triton", "cute"] = attrs.field(
        default="torch", validator=attrs.validators.in_(("torch", "triton", "cute"))
    )
    indexer_impl: Literal["torch", "triton", "cute"] = attrs.field(
        default="torch", validator=attrs.validators.in_(("torch", "triton", "cute"))
    )
    indexer_topk_impl: Literal["torch", "flashinfer", "cudnn", "cute"] = attrs.field(
        default="torch",
        validator=attrs.validators.in_(("torch", "flashinfer", "cudnn", "cute")),
    )
    gdn_impl: Literal["fla", "flash_qla"] = "fla"
    mhc_impl: Literal["torch", "tilelang"] = attrs.field(
        default="torch", validator=attrs.validators.in_(("torch", "tilelang"))
    )
    permute_impl: PermuteImpl = attrs.field(default="torch")
    amp: AutomaticMixedPrecisionConfig | None = attrs.field(default=None)
    fp8: Float8Config | None = attrs.field(default=None)
    moe_impl: MoEImplConfig = attrs.field(factory=DefaultMoEConfig)
    trainable_params_regex: str | None = None
    frozen_params_dtype: Literal["float16", "float32", "bfloat16"] | None = attrs.field(
        default=None
    )
    """Set frozen params dtype instead of default (usually fp32).

    Very useful for reduction of memory usage when full precision is not used,
    e.g. when ckpt for loading is in bf16 or when FSDP param_dtype is bf16.
    """

    @norm_dtype.validator
    def validate_norm_dtype(
        self,
        attribute: "attrs.Attribute[Literal['float32'] | None]",
        value: Literal["float32"] | None,
    ) -> None:
        if (
            value is not None
            and self.parallelism is not None
            and self.parallelism.experimental_pp is not None
        ):
            raise ValueError("norm_dtype is not supported with pipeline parallelism")

    @moe_impl.validator
    def validate_moe_impl(
        self,
        attribute: "attrs.Attribute[MoEImplConfig]",
        value: MoEImplConfig,
    ) -> None:
        if isinstance(value, DefaultMoEConfig):
            return
        if (
            self.parallelism is not None
            and self.parallelism.experimental_pp is not None
        ):
            raise ValueError(f"{value.type} does not support pipeline parallelism")
        if isinstance(value, SonicMoEConfig) and self.fp8 is not None:
            ep = self.parallelism.ep if self.parallelism is not None else None
            if ep is None:
                return
            if not isinstance(ep.ep_impl, AllGatherEPConfig):
                raise ValueError(
                    "sonic-moe FP8 only supports all-gather when expert parallelism is enabled"
                )
            if ep.degree > 8:  # noqa: PLR2004
                raise ValueError(
                    "sonic-moe FP8 supports only intra-node expert parallelism with degree <= 8"
                )
            return
        if self.parallelism is not None and self.parallelism.ep is not None:
            raise ValueError(f"{value.type} requires EP=1 on the training side")
        if self.fp8 is not None:
            raise ValueError(f"{value.type} requires fp8=None")

    @activation_checkpointing.validator
    def validate_activation_checkpointing(
        self,
        attribute: "attrs.Attribute[ActivationCheckpointingConfig | None]",
        value: ActivationCheckpointingConfig | None,
    ) -> None:
        if value is None:
            return
        if (
            self.parallelism is not None
            and self.parallelism.experimental_pp is not None
        ):
            raise ValueError(
                "activation_checkpointing is incompatible with pipeline parallelism; "
                "PP manages activations and checkpointing itself."
            )

    @sdpa_impl.validator
    def validate_sdpa_impl(
        self,
        attribute: "attrs.Attribute[Literal['torch', 'varlen', 'flash-2', 'flash-3', 'flash-4', 'flex', 'compiled-grouped']]",
        value: Literal[
            "torch",
            "varlen",
            "flash-2",
            "flash-3",
            "flash-4",
            "flex",
            "compiled-grouped",
        ],
    ) -> None:
        if value in ("varlen", "flash-3", "flash-4"):
            if (
                self.parallelism is not None
                and (fsdp_config := self.parallelism.fsdp) is not None
                and fsdp_config.mp_policy.param_dtype is not None
            ):
                dtype = fsdp_config.mp_policy.param_dtype
            elif self.amp is not None:
                dtype = self.amp.dtype
            else:
                dtype = None
            if dtype is not None and dtype not in ("float16", "bfloat16"):
                raise ValueError(
                    f"{value} sdpa_impl requires parameter dtype to be"
                    f" float16 or bfloat16, but got {dtype}."
                )

    @permute_impl.validator
    def validate_permute_impl(
        self,
        attribute: "attrs.Attribute[PermuteImpl]",
        value: "PermuteImpl",
    ) -> None:
        if (
            self.parallelism is not None
            and (ep_config := self.parallelism.ep) is not None
            and isinstance(ep_config.ep_impl, AllGatherEPConfig)
            and isinstance(self.moe_impl, DefaultMoEConfig)
            and value != "transformer-engine"
        ):
            raise ValueError(
                "AllGather EP only works with transformer-engine permute"
                f", but got {value}."
            )

    @fp8.validator
    def validate_fp8(
        self,
        attribute: "attrs.Attribute[Float8Config | None]",
        value: Float8Config | None,
    ) -> None:
        if value is None:
            return
        if (
            value.quant_all_gather
            and self.parallelism is not None
            and (
                self.parallelism.fsdp is None
                or not isinstance(self.parallelism.fsdp, YaFSDPConfig | FakeFSDPConfig)
            )
        ):
            raise ValueError("quant_all_gather requires YaFSDP or FakeFSDP.")

    @amp.validator
    def validate_amp(
        self,
        attribute: "attrs.Attribute[AutomaticMixedPrecisionConfig | None]",
        value: AutomaticMixedPrecisionConfig | None,
    ) -> None:
        if value is None:
            return
        if self.parallelism is not None and self.parallelism.fsdp is not None:
            raise ValueError("AMP is not applicable in case of FSDP training.")

    def _build_sdpa_impl(
        self,
        module_fqn: str,
        module: GroupedQueryAttention | GroupedQuerySparseAttention,
    ) -> SDPABase:
        sdpa_classes: dict[str, type[SDPABase]] = {
            "torch": TorchSDPA,
            "varlen": VarlenSDPA,
            "flash-2": Flash2SDPA,
            "flash-3": Flash3SDPA,
            "flash-4": Flash4SDPA,
            "flex": FlexSDPA,
            "compiled-grouped": CompiledGroupedSDPA,
        }
        config = module.config
        impl_class = sdpa_classes[self.sdpa_impl]
        if (
            self.sdpa_impl == "flash-4"
            and config.mla is None
            and config.head_dim % 32 != 0
            and (config.n_heads != config.n_kv_heads or not is_blackwell())
        ):
            logger.info(
                "Downgrading module '%s' from FA4 to FA2 due to head_dim not being a multiple of 32 outside Blackwell MHA.",
                module_fqn,
            )
            impl_class = Flash2SDPA
        return impl_class(config)

    @frozen_params_dtype.validator
    def validate_frozen_params_dtype(
        self,
        attribute: "attrs.Attribute[Literal['float16', 'float32', 'bfloat16']]",
        value: Literal["float16", "float32", "bfloat16"] | None,
    ) -> None:
        if value is None:
            return

        if not self.trainable_params_regex:
            raise ValueError(
                "frozen_params_dtype specified, but trainable_params_regex is not. Forgot to apply parameter freezing using OptimizationsConfig?"
            )

    def _build_gated_delta_rule_impl(
        self,
        _module_fqn: str,
        module: GatedDeltaNet,
    ) -> GatedDeltaRuleBase:
        gated_delta_rule_classes: dict[str, type[GatedDeltaRuleBase]] = {
            "fla": FLAGatedDeltaRule,
            "flash_qla": FlashQLAGatedDeltaRule,
        }
        return gated_delta_rule_classes[self.gdn_impl](module.config)

    def _build_sparse_sdpa_impl(self, module: SparseAttentionBase) -> SparseSDPABase:
        sparse_sdpa_classes: dict[str, type[SparseSDPABase]] = {
            "torch": TorchSparseSDPA,
            "triton": TritonSparseSDPA,
            "cute": CuTeSparseSDPA,
        }
        impl_class = sparse_sdpa_classes[self.sparse_sdpa_impl]
        return impl_class(module.config)

    def _build_indexer_scorer_impl(self) -> IndexerScorerImplBase:
        scorer_classes: dict[str, type[IndexerScorerImplBase]] = {
            "torch": TorchIndexerScorer,
            "triton": TritonIndexerScorer,
            "cute": CuTeIndexerScorer,
        }
        return scorer_classes[self.indexer_impl]()

    def _build_indexer_topk_impl(self, module: LightningIndexer) -> IndexerTopKImplBase:
        if self.indexer_topk_impl == "cute":
            return CuTeIndexerTopKImpl(module.config.n_index_heads)
        topk_classes: dict[str, type[IndexerTopKImplBase]] = {
            "torch": TorchIndexerTopKImpl,
            "flashinfer": FlashInferIndexerTopKImpl,
            "cudnn": CuDNNIndexerTopKImpl,
        }
        return topk_classes[self.indexer_topk_impl]()

    def apply_kernels(self, model: nn.Module) -> None:
        apply_norm_dtype(model, self.norm_dtype)
        if self.fp8 is None:
            self.moe_impl.apply(model)

        norm_classes: dict[str, type[RMSNormImplBase]] = {
            "liger": LigerRMSNorm,
            "torch": TorchRMSNorm,
        }
        permute_classes: dict[str, type[BasePermute]] = {
            "torch": TorchPermute,
            "transformer-engine-index": TransformerEngineIndexPermute,
            "transformer-engine": TransformerEnginePermute,
        }
        mhc_classes = {"torch": TorchMHCImpl, "tilelang": TileLangMHCImpl}
        for module_fqn, module in model.named_modules():
            if isinstance(module, MHCModule):
                module.impl = mhc_classes[self.mhc_impl](module.dim, module.config)
            if isinstance(module, GroupedQueryAttention) or (
                isinstance(module, GroupedQuerySparseAttention)
                and module.config.sparsity_regime == "dense"
            ):
                module.sdpa_impl = self._build_sdpa_impl(module_fqn, module)
            elif isinstance(module, SparseAttentionBase):
                module.sparse_sdpa_impl = self._build_sparse_sdpa_impl(module)
            if isinstance(module, RMSNorm):
                module.impl = norm_classes[self.rms_norm_impl](module.config)
            if isinstance(module, LightningIndexer):
                module.scorer_impl = self._build_indexer_scorer_impl()
                module.topk_impl = self._build_indexer_topk_impl(module)
            if isinstance(module, GatedDeltaNet):
                module.gated_delta_rule_impl = self._build_gated_delta_rule_impl(
                    module_fqn,
                    module,
                )
            if isinstance(module, MoEMLP):
                module.permute_impl = (
                    permute_classes[self.permute_impl](module.config)
                    if (
                        self.parallelism is None
                        or (ep_config := self.parallelism.ep) is None
                        or not isinstance(ep_config.ep_impl, HybridEPConfig)
                    )
                    else None
                )

    def apply(
        self,
        model: nn.Module,
        *,
        parallel_dims: ParallelDims | None = None,
        skip_init: bool = False,
    ) -> None:
        self.apply_kernels(model)
        if self.trainable_params_regex is not None:
            apply_parameter_freezing(
                model,
                self.trainable_params_regex,
                TORCH_DTYPE_MAP[self.frozen_params_dtype]
                if self.frozen_params_dtype
                else None,
            )
        if self.fp8 is not None:
            assert isinstance(model, Float8Module)
            model.apply_float8(self.fp8)
            if isinstance(self.moe_impl, SonicMoEConfig):
                from ydt_core.nn.modules.moe import (  # noqa: PLC0415
                    DefaultMoEForwardImpl,
                    MoE,
                )

                self.moe_impl.apply(model, self.fp8)
                if (
                    self.parallelism is not None
                    and self.parallelism.ep is not None
                    and isinstance(self.parallelism.ep.ep_impl, AllGatherEPConfig)
                ):
                    for name, module in model.named_modules():
                        if (
                            isinstance(module, MoE)
                            and isinstance(module.forward_impl, DefaultMoEForwardImpl)
                            and not isinstance(
                                module.experts.permute_impl, TransformerEnginePermute
                            )
                        ):
                            raise ValueError(
                                f"AllGather EP requires transformer-engine permute for ordinary MoE {name!r}"
                            )
        if self.activation_checkpointing is not None:
            self.activation_checkpointing.apply(model)
        if self.compile is not None:
            assert isinstance(model, CompiledModuleBase)
            model.apply_compile(self.compile)
        if self.parallelism is not None:
            assert parallel_dims is not None
            self.parallelism.apply(model, parallel_dims, skip_init=skip_init)

    def init(
        self, model: nn.Module, *, parallel_dims: ParallelDims | None = None
    ) -> None:
        if isinstance(self.moe_impl, SonicMoEConfig) and self.fp8 is not None:
            if (
                parallel_dims is not None
                and parallel_dims.local_world_size % parallel_dims.ep != 0
            ):
                raise ValueError(
                    "sonic-moe FP8 requires expert-parallel ranks on the same node"
                )
        if self.parallelism is not None:
            assert parallel_dims is not None
            self.parallelism.init(model, parallel_dims)


def ensure_no_tied_weights(model: nn.Module) -> None:
    param_id_to_name: dict[int, str] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        if (existing_name := param_id_to_name.get(id(param))) is not None:
            raise ValueError(f"Found tied weights: {name!r} and {existing_name!r}")
        param_id_to_name[id(param)] = name


def apply_parameter_freezing(
    model: nn.Module,
    trainable_params_regex: str,
    frozen_dtype: torch.dtype | None = None,
) -> None:
    trainable_pattern = re.compile(trainable_params_regex)
    for name, param in model.named_parameters():
        if not trainable_pattern.fullmatch(name):
            param.requires_grad = False
    trainable_params = [name for name, p in model.named_parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("trainable_params_regex specified, but matches no parameters.")
    logger.info(f"Trainable parameters: {trainable_params}.")

    if frozen_dtype is not None:
        ensure_no_tied_weights(model)
        for submodule in model.modules():
            for name, param in submodule.named_parameters(recurse=False):
                if param.requires_grad:
                    continue
                assert type(param.data) is torch.Tensor, (
                    f"Param dtype change should be applied before FSDP, {type(param.data)=}"
                )
                setattr(
                    submodule,
                    name,
                    nn.Parameter(param.to(frozen_dtype), requires_grad=False),
                )
