"""Exact-size pinned host memory for actor offload, registered once and never freed.

Pinning offload buffers has two traps (arXiv 2610.28998, Sec. 3.2.1): PyTorch's caching host
allocator rounds every block up to a power of two and never returns it, and registering a
pageable tensor in place breaks once that tensor is freed and its address reused (the next
cudaHostRegister on the range fails and the rank dies). Every region here is its own
page-aligned anonymous mapping of exact size, registered once and kept for the process lifetime,
so registered memory is never freed or reused.
"""

from __future__ import annotations

import mmap
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Iterable

_ALIGN = 256

# Mappings and their tensors stay referenced here so no registered range is ever unmapped.
_REGIONS: list[tuple[mmap.mmap, torch.Tensor]] = []
_REGISTERED_BYTES = 0


def pinned_allocated_bytes() -> int:
    """Page-rounded bytes registered by PinnedArena in this process."""
    return _REGISTERED_BYTES


def _align_up(size: int, alignment: int) -> int:
    return (size + alignment - 1) // alignment * alignment


def pinned_region(nbytes: int) -> torch.Tensor:
    """Return ``nbytes`` of page-locked host memory as a flat uint8 tensor."""
    if nbytes == 0:
        return torch.empty(0, dtype=torch.uint8, device="cpu")
    size = _align_up(nbytes, mmap.PAGESIZE)
    mapping = mmap.mmap(-1, size)
    data = torch.frombuffer(mapping, dtype=torch.uint8)
    runtime = torch.cuda.cudart()  # type: ignore[no-untyped-call]
    error = runtime.cudaHostRegister(data.data_ptr(), size, 0)
    if int(error) != 0:
        raise RuntimeError(f"cudaHostRegister of {size} bytes failed: {error}")
    global _REGISTERED_BYTES  # noqa: PLW0603
    _REGIONS.append((mapping, data))
    _REGISTERED_BYTES += size
    return data[:nbytes]


def pinned_empty_like(tensor: torch.Tensor) -> torch.Tensor:
    """Host tensor with ``tensor``'s shape and dtype in its own exact-size pinned region."""
    data = pinned_region(tensor.numel() * tensor.element_size())
    return data.view(tensor.dtype).view(tensor.shape)


def replace_storage_with_pinned_(tensors: Iterable[torch.Tensor]) -> int:
    """Replace nonempty pageable host buffers in place, discarding their contents.

    Returns the number of arena bytes used, including alignment padding.
    """
    tensors = [t for t in tensors if t.numel() and not t.is_pinned()]
    if not tensors:
        return 0

    offsets = []
    total = 0
    for tensor in tensors:
        total = _align_up(total, _ALIGN)
        offsets.append(total)
        total += tensor.nbytes

    arena = pinned_region(total)
    storage = arena.untyped_storage()
    for tensor, offset in zip(tensors, offsets, strict=True):
        # DCP clones views backed by larger storage and retains the copies until the file is written.
        # A storage slice exposes only this tensor's bytes while sharing the registered mapping.
        end = offset + tensor.nbytes
        view = arena[offset:end].view(tensor.dtype).view(tensor.shape)
        tensor.set_(storage[offset:end], 0, view.size(), view.stride())
    return total
