from __future__ import annotations

import torch.distributed as dist


def p2p_nccl_options(max_ctas: int | None) -> dist.ProcessGroupNCCL.Options | None:
    if max_ctas is None:
        return None
    options = dist.ProcessGroupNCCL.Options()
    options.config.max_ctas = max_ctas
    return options
