"""Every rank receives all input shards concatenated in rank order.

Run on eight GPUs in two intra groups of four:
    mpirun -np 8 python3 -m mpi4py tests/test_all_gather_minimal.py --intra-size 4
"""

import argparse

import torch
import yccl

from utils import distributed_world


def test_all_gather(rank, world_size, pg, args):
    if args.intra_size < 1 or world_size % args.intra_size:
        raise ValueError("--intra-size must be positive and divide the number of ranks")

    allocator = yccl.Allocator()
    # Consecutive ranks form an intra group; matching positions form an inter group.
    handle = yccl.LightHandle(
        inter_color=rank % args.intra_size,
        intra_color=rank // args.intra_size,
        allocator=allocator,
        pg=pg,
        all_gather_stages=args.all_gather_stages,
        all_gather_send_stages=args.all_gather_send_stages,
    )

    shard_size = 1024 * 1024  # elements per rank
    dtype = getattr(torch, args.dtype)
    shard_bytes = shard_size * dtype.itemsize
    source = allocator.allocate(shard_bytes).view(dtype)
    output = allocator.allocate(world_size * shard_bytes).view(dtype)
    handle.register_for_output(output)

    # AllGather copies bytes exactly, so the same bytewise check works for BF16 and FP8.
    # Every rank generates the same table on its GPU and sends its own row.
    generator = torch.Generator(device=source.device).manual_seed(42)
    expected_bytes = torch.randint(
        256, (world_size, shard_bytes), dtype=torch.uint8, device=source.device, generator=generator
    )
    source.view(torch.uint8).copy_(expected_bytes[rank])
    output.view(torch.uint8).zero_()

    handle.all_gather(source, output)
    gathered = output.view(torch.uint8).view(world_size, shard_bytes)
    assert torch.equal(gathered, expected_bytes), f"Rank {rank}: full shards differ"

    # AllGather accepts an unaligned input slice and writes the result
    # into a prefix of the registered output buffer.
    sliced_source = source[1:-2]
    output_prefix = output[:world_size * sliced_source.numel()]
    output.view(torch.uint8).fill_(255)
    handle.all_gather(sliced_source, output_prefix)
    gathered = output_prefix.view(torch.uint8).view(world_size, -1)
    expected_slice = expected_bytes[:, dtype.itemsize : -2 * dtype.itemsize]
    assert torch.equal(gathered, expected_slice), f"Rank {rank}: sliced shards differ"
    tail = output[output_prefix.numel():].view(torch.uint8)
    assert torch.all(tail == 255).item(), f"Rank {rank}: wrote beyond the output slice"
    assert torch.equal(source.view(torch.uint8), expected_bytes[rank]), f"Rank {rank}: input was modified"

    # For in-place AllGather, each rank uses its own row of the output as input.
    output.view(torch.uint8).zero_()
    local_row = output.narrow(0, rank * shard_size, shard_size)
    local_row.view(torch.uint8).copy_(expected_bytes[rank])
    handle.all_gather(local_row, output)
    gathered = output.view(torch.uint8).view(world_size, shard_bytes)
    assert torch.equal(gathered, expected_bytes), f"Rank {rank}: in-place shards differ"

    # Input and output may overlap only for in-place AllGather. The input must
    # start at this rank's shard in the output, at element offset rank * input.numel().
    misplaced_input = local_row[1:]
    output_prefix = output[:world_size * misplaced_input.numel()]
    try:
        handle.all_gather(misplaced_input, output_prefix)
    except RuntimeError as error:
        assert "local rank's output shard" in str(error), str(error)
    else:
        raise AssertionError(f"Rank {rank}: AllGather accepted a misplaced in-place input")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--intra-size", type=int, default=2, help="Number of ranks in each intra group")
    parser.add_argument("--all-gather-stages", type=int, help="Receive stage count")
    parser.add_argument("--all-gather-send-stages", type=int, help="Send stage count (defaults to receive count)")
    parser.add_argument("--dtype", choices=("bfloat16", "float8_e4m3fn"), default="bfloat16")
    parser.add_argument("--frontend", choices=("mpi", "pg"), default="mpi")
    args = parser.parse_args()
    with distributed_world(args.frontend) as (rank, world_size, pg):
        test_all_gather(rank, world_size, pg, args)
