import cattrs
from cattrs.strategies import configure_tagged_union

from .gdn import GatedDeltaNet, GatedDeltaNetConfig
from .gdn2 import GatedDeltaNet2, GatedDeltaNet2Config
from .gqa import GroupedQueryAttentionConfig
from .kda import KimiGatedDeltaNet, KimiGatedDeltaNetConfig
from .sparse_attention.gqsa import GroupedQuerySparseAttentionConfig

type AttentionConfigRegistry = (
    GroupedQueryAttentionConfig
    | GatedDeltaNetConfig
    | GatedDeltaNet2Config
    | KimiGatedDeltaNetConfig
    | GroupedQuerySparseAttentionConfig
)
LINEAR_ATTENTION_CLASSES = GatedDeltaNet | KimiGatedDeltaNet | GatedDeltaNet2


configure_tagged_union(
    AttentionConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)
