"""ReduceScatter sums the inputs across ranks and leaves each rank's shard in its input buffer.

Run on eight GPUs in two intra groups of four:
    mpirun -np 8 python3 -m mpi4py tests/test_reduce_scatter_minimal.py --intra-size 4
"""

import argparse

import torch
import yccl

from utils import distributed_world


SHARD_SIZE = 1024 * 1024  # BF16 elements per rank; each shard must span a multiple of 16 bytes.


def _make_shard(sender, receiver, world_size, device):
    """Regenerate the same contribution on the sender and on the receiver."""
    generator = torch.Generator(device=device).manual_seed(sender * world_size + receiver)
    shard = torch.randn(SHARD_SIZE, device=device, generator=generator, dtype=torch.float32).to(torch.bfloat16)
    # The first element exposes the summation order. Summing large and -large first
    # leaves 1. Summing 1 and large first rounds back to large in FP32, so the two
    # large terms then cancel and leave 0.
    large = 2**25
    shard[0] = (large, -large, 1, 0)[sender % 4]
    return shard


def _expected_shard(receiver, world_size, intra_size, device, low_contention):
    total = torch.zeros(SHARD_SIZE, dtype=torch.float32, device=device)
    for first_rank in range(0, world_size, intra_size):
        senders = list(range(first_rank, first_rank + intra_size))
        # Low-contention sums in rank order. The default kernel adds the local GPU first.
        if not low_contention:
            local_sender = senders.pop(receiver % intra_size)
            senders.insert(0, local_sender)
        group_sum = torch.zeros_like(total)
        for sender in senders:
            group_sum += _make_shard(sender, receiver, world_size, device)
        # Each intra group sends its partial sum as BF16. The receiver adds those in FP32.
        total += group_sum.to(torch.bfloat16)
    return total.to(torch.bfloat16)


def test_reduce_scatter(rank, world_size, pg, args):
    if args.intra_size < 1 or world_size % args.intra_size:
        raise ValueError("--intra-size must be positive and divide the number of ranks")

    allocator = yccl.Allocator()
    handle = yccl.LightHandle(
        inter_color=rank % args.intra_size,
        intra_color=rank // args.intra_size,
        allocator=allocator,
        pg=pg,
    )
    settings = handle.get_runtime_settings()
    if args.low_contention:
        settings.use_low_contention_reduce_scatter = True
        handle.update_runtime_settings(settings)

    shard_bytes = SHARD_SIZE * torch.bfloat16.itemsize
    data = allocator.allocate(world_size * shard_bytes).view(torch.bfloat16)
    handle.register_for_output(data)
    # Scratch holds one partially reduced shard per inter rank.
    scratch = allocator.allocate(handle.inter_size * shard_bytes)
    handle.register_for_output(scratch)

    # Row i holds this rank's contribution to the result on rank i.
    input_rows = torch.stack([
        _make_shard(rank, receiver, world_size, data.device) for receiver in range(world_size)
    ])
    rows = data.view(world_size, SHARD_SIZE)
    rows.copy_(input_rows)
    handle.reduce_scatter(data, scratch)
    expected = _expected_shard(rank, world_size, args.intra_size, data.device, settings.use_low_contention_reduce_scatter)
    assert torch.equal(rows[rank], expected), f"Rank {rank}: reduced shard differs"

    # Reuse the registered start address with a shorter, 16-byte-aligned shard per rank.
    short_size = SHARD_SIZE // 2
    data_prefix = data[:world_size * short_size]
    # Scratch can start at any 16-byte-aligned offset in its allocation, provided
    # the view has room for one partial shard per inter rank.
    scratch_bytes = handle.inter_size * short_size * data.element_size()
    scratch_view = scratch.narrow(0, 16, scratch_bytes)
    handle.register_for_output(scratch_view)
    short_rows = data_prefix.view(world_size, short_size)
    short_rows.copy_(input_rows[:, :short_size])
    handle.reduce_scatter(data_prefix, scratch_view)
    assert torch.equal(short_rows[rank], expected[:short_size]), f"Rank {rank}: prefix shard differs"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--intra-size", type=int, default=2, help="Number of ranks in each intra group")
    parser.add_argument("--low-contention", action="store_true", help="Enable low-contention intra-group reduction")
    parser.add_argument("--frontend", choices=("mpi", "pg"), default="mpi")
    args = parser.parse_args()
    with distributed_world(args.frontend) as (rank, world_size, pg):
        test_reduce_scatter(rank, world_size, pg, args)
