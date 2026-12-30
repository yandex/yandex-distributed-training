# mypy: disable-error-code="no-untyped-call,no-untyped-def"
"""CUDA kernels for memory-efficient cross entropy loss.

Provides JIT-compiled CUDA extensions for:
- ``sum_exp_minus_max``: Computes sum(exp(logits - max)) in float32 precision
  using block reduction, avoiding full materialization of the softmax tensor.
- ``cross_entropy_backward``: In-place backward pass for bf16/fp16 logits,
  computing gradients without materializing the full softmax.

Originally from deepspeed_megatron_3d (megatron/fused_kernels/).
"""

import functools
import os
import pathlib

import torch
from torch.utils import cpp_extension

_KERNEL_NAME = "cross_entropy_utils"


@functools.lru_cache(maxsize=1)
def load_cross_entropy_utils():
    """JIT-compile (once) and load the cross_entropy_utils CUDA extension.

    Returns a module with two functions:
    - ``sum_exp_minus_max(logits, maxes, out, temperature)``
    - ``cross_entropy_backward(logits, logits_max, logsumexp, targets,
      is_target_in_vocab_part, grad_output)``

    The result is cached so the kernel is compiled only once per process.
    """
    srcpath = pathlib.Path(__file__).parent.absolute()
    build_dir = srcpath / "build" / _KERNEL_NAME
    os.makedirs(build_dir, exist_ok=True)

    # Try loading pre-compiled first
    try:
        return cpp_extension._import_module_from_library(
            _KERNEL_NAME, str(build_dir), True
        )
    except ImportError:
        pass

    sources = [
        srcpath / "cross_entropy_utils_cuda.cpp",
        srcpath / "cross_entropy_utils_cuda_kernel.cu",
        srcpath / "block_reduce.cu",
    ]

    arch = "".join(str(x) for x in torch.cuda.get_device_capability())

    return cpp_extension.load(
        name=_KERNEL_NAME,
        sources=[str(s) for s in sources],
        build_directory=str(build_dir),
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-gencode",
            f"arch=compute_{arch},code=sm_{arch}",
            "--use_fast_math",
            "-maxrregcount=50",
        ],
        verbose=int(os.environ.get("RANK", "0")) == 0,
    )
