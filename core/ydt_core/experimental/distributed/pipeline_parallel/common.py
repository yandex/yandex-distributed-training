from collections.abc import Callable
from enum import Enum
from typing import Literal, TypedDict

import torch


class StageType(Enum):
    FORWARD = "FORWARD"
    BACKWARD = "BACKWARD"
    GRAD_W = "GRAD_W"
    SEND = "SEND"
    RECV = "RECV"
    OFFLOAD = "OFFLOAD"
    LOAD = "LOAD"
    FORWARD_NO_GRAD = "FORWARD_NO_GRAD"
    UNSHARD = "UNSHARD"
    RESHARD = "RESHARD"
    REDUCE = "REDUCE"
    SEND_RECV = "SEND_RECV"
    YCCL_SEND = "YCCL_SEND"
    YCCL_RECV = "YCCL_RECV"
    YCCL_SEND_RECV = "YCCL_SEND_RECV"
    DROP_TENSOR = "DROP_TENSOR"
    OPTIMIZER_STEP = "OPTIMIZER_STEP"


MODEL_STAGES = frozenset({StageType.FORWARD, StageType.BACKWARD, StageType.GRAD_W})
FSDP_STAGES = frozenset({StageType.UNSHARD, StageType.RESHARD, StageType.REDUCE})
SEND_STAGES = frozenset({StageType.SEND, StageType.YCCL_SEND})
RECV_STAGES = frozenset({StageType.RECV, StageType.YCCL_RECV})
P2P_STAGES = (
    SEND_STAGES
    | RECV_STAGES
    | frozenset({StageType.SEND_RECV, StageType.YCCL_SEND_RECV})
)


class SourceType(Enum):
    GRAD_W_ACTIVATION = 1
    ACTIVATION = 2
    FWD_OUTPUT = 3
    BWD_OUTPUT = 4
    PARAM = 5
    GRAD = 6


class StageControllerMode(Enum):
    IDLE = 1
    GATHER_META = 2
    PROFILING = 3
    RUN = 4


STAGE_TYPE_TO_SOURCE = {
    StageType.FORWARD: SourceType.FWD_OUTPUT,
    StageType.BACKWARD: SourceType.BWD_OUTPUT,
    StageType.GRAD_W: SourceType.GRAD_W_ACTIVATION,
}

DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

DISPATCH_TAG = "token_dispatch"
COMBINE_TAG = "token_combine"
RESIDUAL_ADD_TAG = "residual_add"
MOE_EXPERT_TAG = "moe_expert"
ROUTER_TAG = "moe_router"
LBL_TAG = "load_balancing_loss"
ATTACH_Z_LOSSES_TAG = "attach_z_losses"
ZLOSS_TAG = "z_loss"
LM_HEAD_TAG = "lm_head"
MTP_HEAD_TAG = "mtp_lm_head"
EMBEDDING_TAG = "embedding"
LAYER_NORM_TAG = "layer_norm"
RMS_NORM_TAG = "rms_norm"
ROPE_TAG = "rope"
MROPE_TAG = "mrope"
LINEAR_TAG = "linear"
CONV1D_TAG = "conv1d"
GATED_DELTA_NET_TAG = "gated_delta_net"
GATED_DELTA_NET_2_TAG = "gated_delta_net_2"
GQA_TAG = "gqa"
GQA_QKVG_PROJ_TAG = "gqa_qkvg_proj"
GQA_OUTPUT_PROJ_TAG = "gqa_output_proj"
FLA_GATED_DELTA_RULE_TAG = "fla_gated_delta_rule"
FUSED_NORM_GATE_TAG = "fused_norm_gate"
GATED_DELTA_NET_QKVGAB_PROJ_TAG = "gated_delta_net_qkvgab_proj"
GATED_DELTA_NET_NORM_GATE_OUTPUT_PROJ_TAG = "gated_delta_net_norm_gate_output_proj"
ULYSSES_SDPA_PRE_ALL_TO_ALL_TAG = "ulysses_sdpa_pre_all_to_all"
ULYSSES_SDPA_QKV_ALL_TO_ALL_TAG = "ulysses_sdpa_qkv_all_to_all"
ULYSSES_SDPA_OUTPUT_ALL_TO_ALL_TAG = "ulysses_sdpa_output_all_to_all"
ULYSSES_SDPA_POST_ALL_TO_ALL_TAG = "ulysses_sdpa_post_all_to_all"
ULYSSES_GATED_DELTA_RULE_TAG = "ulysses_gated_delta_rule"
ULYSSES_GDN_PRE_ALL_TO_ALL_TAG = "ulysses_gdn_pre_all_to_all"
ULYSSES_GDN_QKVAB_ALL_TO_ALL_TAG = "ulysses_gdn_qkvab_all_to_all"
ULYSSES_GDN_OUTPUT_ALL_TO_ALL_TAG = "ulysses_gdn_output_all_to_all"
ULYSSES_GDN_POST_ALL_TO_ALL_TAG = "ulysses_gdn_post_all_to_all"
TORCH_SDPA_TAG = "torch_sdpa"
FLASH_3_SDPA_TAG = "flash_3_sdpa"
CROSS_ENTROPY_TAG = "cross_entropy"
MTP_LOSS_TAG = "mtp_loss"
VLM_CONTIGUOUS_VIEW_TAG = "vlm_contiguous_view"
VLM_GATHER_VISION_FEATURES_TAG = "vlm_gather_vision_features"
VLM_INJECT_VISION_EMBEDDINGS_TAG = "vlm_inject_vision_embeddings"
VISION_EMBEDDING_TAG = "vision_embedding"
BUILD_ATTENTION_MASK_TAG = "build_attention_mask"

CHECKPOINTING_EXCEPTIONS_OP_NAMES = (
    LINEAR_TAG,
    EMBEDDING_TAG,
    LAYER_NORM_TAG,
    RMS_NORM_TAG,
    VLM_CONTIGUOUS_VIEW_TAG,
    VLM_GATHER_VISION_FEATURES_TAG,
    VLM_INJECT_VISION_EMBEDDINGS_TAG,
    VISION_EMBEDDING_TAG,
)
EP_COMM_TAGS = (DISPATCH_TAG, COMBINE_TAG)

ChunkPartitioningStrategy = Literal["contiguous_balanced", "cyclic_balanced"]
FSDPGroupingStrategy = Literal[
    "match_stage_groups",
    "per_module",
    "experts_shard",
    "experts_projwise_shard",
]

ModuleId = str


class GradWSpec(TypedDict):
    num_inputs: int
    num_outputs: int


class GradWRecord(TypedDict):
    grad_w_func: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, ...]]
    inputs: tuple[torch.Tensor, torch.Tensor]
    params: tuple[torch.Tensor, ...]
    grad_w_spec: GradWSpec
