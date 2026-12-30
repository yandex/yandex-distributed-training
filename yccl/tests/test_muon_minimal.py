"""Each rank sends a slice of its input to the next rank in a ring over all ranks.

Run on eight GPUs:
    mpirun -np 8 python3 -m mpi4py tests/test_muon_minimal.py
"""

import argparse

import torch
import yccl

from utils import distributed_world


def _message_size(receiver):
    # Odd ranks receive a larger message and need a larger output buffer.
    return 2049 if receiver % 2 else 1025


def _input_bytes(rank, size, device):
    # The byte pattern depends on both source rank and position. Leave 255 for untouched output.
    positions = torch.arange(size, device=device, dtype=torch.int32)
    return ((31 * rank + positions) % 251).to(torch.uint8)


def test_muon(rank, world_size, pg):
    allocator = yccl.Allocator()
    handle = yccl.LightHandle(inter_color=0, intra_color=rank, allocator=allocator, pg=pg)

    next_peer = (rank + 1) % world_size
    prev_peer = (rank - 1) % world_size
    send_bytes = _message_size(next_peer)
    recv_bytes = _message_size(rank)
    src_offset, dst_offset = 3, 5

    source = allocator.allocate(src_offset + send_bytes)
    output = allocator.allocate(dst_offset + recv_bytes + 1)
    handle.register_for_output(output)
    source.copy_(_input_bytes(rank, source.numel(), source.device))
    output.fill_(255)

    schema = yccl.Schema(
        sends=[
            yccl.SchemaSend(
                src_offset=src_offset,
                num_bytes=send_bytes,
                dst_rank=next_peer,
                dst_offset=dst_offset,
            ),
        ],
        recv_ranks=[prev_peer],
    )
    handle.muon_all_to_all(source, output, schema)

    # The previous peer supplies the payload. The leading and trailing bytes stay untouched.
    expected = torch.full_like(output, 255)
    expected[dst_offset:-1] = _input_bytes(prev_peer, src_offset + recv_bytes, output.device)[src_offset:]
    assert torch.equal(output, expected), f"Rank {rank}: Muon output differs"

    # Every rank tries a one-byte write just past its destination's registered output.
    remote_capacity = dst_offset + send_bytes + 1
    invalid_schema = yccl.Schema(
        sends=[
            yccl.SchemaSend(
                src_offset=0,
                num_bytes=1,
                dst_rank=next_peer,
                dst_offset=remote_capacity,
            ),
        ],
        recv_ranks=[prev_peer],
    )
    try:
        handle.muon_all_to_all(source, output, invalid_schema)
    except RuntimeError as error:
        assert "destination output capacity" in str(error), str(error)
    else:
        raise AssertionError(f"Rank {rank}: Muon accepted an out-of-bounds destination")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frontend", choices=("mpi", "pg"), default="mpi")
    args = parser.parse_args()
    with distributed_world(args.frontend) as (rank, world_size, pg):
        test_muon(rank, world_size, pg)
