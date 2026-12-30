"""Run the YCCL functional tests on one host with eight GPUs and the PG frontend.

Suspend/resume uses cuda-bindings to inspect the GPU memory mappings.

    mpirun -np 8 -x YCCL_EXPERIMENTAL_MAX_SENDS=2 python3 -m mpi4py tests/test_functional.py
"""

import os
from unittest.mock import patch

import torch
import yccl

from utils import distributed_world


SHARD_SIZE = 1024  # BF16 elements per rank
SHARD_BYTES = SHARD_SIZE * torch.bfloat16.itemsize


def _make_handle(allocator, rank, intra_size, pg):
    return yccl.LightHandle(
        inter_color=rank % intra_size,
        intra_color=rank // intra_size,
        allocator=allocator,
        pg=pg,
    )


def _expected_rows(world_size, offset, device):
    values = torch.arange(world_size, device=device) + offset
    return values.to(torch.bfloat16).view(world_size, 1).expand(world_size, SHARD_SIZE)


def test_gpu_to_nic_mapping():
    mapping = yccl.get_gpu_to_nic_mapping()
    num_gpus = torch.cuda.device_count()
    assert len(mapping) == num_gpus, f"Expected {num_gpus} GPU-to-NIC entries, got {len(mapping)}"


def test_shared_buffers(rank, world_size, intra_size, pg):
    allocator = yccl.Allocator()
    gather = _make_handle(allocator, rank, intra_size, pg)
    # With one rank per intra group, Muon peers are world ranks.
    exchange = yccl.LightHandle(inter_color=0, intra_color=rank, allocator=allocator, pg=pg)

    shard = allocator.allocate(SHARD_BYTES).view(torch.bfloat16)
    shared = allocator.allocate(world_size * SHARD_BYTES).view(torch.bfloat16)
    scratch = allocator.allocate(exchange.inter_size * SHARD_BYTES)
    gather.register_for_output(shared)
    exchange.register_for_output(shared)
    exchange.register_for_output(shard)
    exchange.register_for_output(scratch)

    # AllGather writes one row per rank. ReduceScatter on the second handle uses
    # that same tensor in place, so the reduced local row is world_size times its input.
    shard.fill_(rank + 1)
    gather.all_gather(shard, shared)
    rows = shared.view(world_size, SHARD_SIZE)
    gathered = rows.clone()
    exchange.reduce_scatter(shared, scratch)

    # Send the reduced row around a ring, reusing the original AllGather input as the destination.
    prev_rank = (rank - 1) % world_size
    schema = yccl.Schema(
        sends=[
            yccl.SchemaSend(
                src_offset=rank * SHARD_BYTES,
                num_bytes=SHARD_BYTES,
                dst_rank=(rank + 1) % world_size,
                dst_offset=0,
            ),
        ],
        recv_ranks=[prev_rank],
    )
    shard.zero_()
    exchange.muon_all_to_all(shared.view(torch.uint8), shard.view(torch.uint8), schema)

    expected = _expected_rows(world_size, 1, shard.device)
    assert torch.equal(gathered, expected), f"Rank {rank}: AllGather rows differ"
    assert torch.equal(rows[rank], expected[rank] * world_size), f"Rank {rank}: reduced row differs"
    assert torch.equal(shard, expected[prev_rank] * world_size), f"Rank {rank}: received row differs"


def test_peer_prefix_requires_multicast(rank, world_size, intra_size, pg):
    allocator = yccl.Allocator()
    handle = _make_handle(allocator, rank, intra_size, pg)
    output = allocator.allocate(world_size * SHARD_BYTES)

    # Only rank 0 requests the prefix without multicast. Every group must see the failure.
    with patch.dict(os.environ, {
        "YCCL_EXPERIMENTAL_USE_MULTICAST_ALL_GATHER": "0" if rank == 0 else "1",
        "YCCL_EXPERIMENTAL_MULTICAST_PEER_PREFIX": "1" if rank == 0 else "0",
    }):
        try:
            handle.register_for_output(output)
        except RuntimeError as error:
            assert "YCCL_EXPERIMENTAL_MULTICAST_PEER_PREFIX requires multicast" in str(error), str(error)
        else:
            raise AssertionError(f"Rank {rank} accepted a peer prefix without multicast")


def _multicast_supported():
    from cuda.bindings import driver
    from mpi4py import MPI

    attr = driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED
    status, supported = driver.cuDeviceGetAttribute(attr, torch.cuda.current_device())
    assert status == driver.CUresult.CUDA_SUCCESS
    return MPI.COMM_WORLD.allreduce(supported, op=MPI.LAND)


def test_all_gather_writes_to_registered_slice(rank, world_size, intra_size, pg, multicast=False):
    allocator = yccl.Allocator()
    handle = _make_handle(allocator, rank, intra_size, pg)
    shard = allocator.allocate(SHARD_BYTES).view(torch.bfloat16)
    shard.fill_(rank + 1)

    offset = 0 if multicast else 16
    end = offset + world_size * SHARD_BYTES
    storage = allocator.allocate(end + 16)
    storage.fill_(255)
    output = storage[offset:end].view(torch.bfloat16)
    with patch.dict(os.environ, {"YCCL_EXPERIMENTAL_USE_MULTICAST_ALL_GATHER": "1" if multicast else "0"}):
        if multicast:
            shifted = storage[16:end + 16]
            last = world_size - 1
            for bad, message in (
                (shifted, "rank 0 must start at its allocation base"),
                (storage[1:end + 1] if rank == last else output, f"rank {last} must start at its allocation base"),
                (storage[:end - 16] if rank == last else output, f"rank {last} has {end - 16} bytes"),
            ):
                try:
                    handle.register_for_output(bad)
                except RuntimeError as error:
                    assert message in str(error), str(error)
                else:
                    raise AssertionError(f"Rank {rank} accepted incompatible multicast output views")
        handle.register_for_output(output)
    handle.all_gather(shard, output)

    rows = output.view(world_size, SHARD_SIZE)
    assert torch.equal(rows, _expected_rows(world_size, 1, shard.device)), f"Rank {rank}: gathered rows differ"
    assert torch.all(storage[:offset] == 255).item(), f"Rank {rank}: wrote before the registered view"
    assert torch.all(storage[end:] == 255).item(), f"Rank {rank}: wrote after the registered view"


def _has_backing_memory(tensor):
    from cuda.bindings import driver

    attribute = driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_MAPPED
    status, (mapped,) = driver.cuPointerGetAttributes(1, [attribute], tensor.data_ptr())
    assert status == driver.CUresult.CUDA_SUCCESS, f"Could not query CUDA memory mapping: {status}"
    return mapped


def test_suspend_resume(rank, world_size, intra_size, pg):
    allocator = yccl.Allocator()
    first = _make_handle(allocator, rank, intra_size, pg)
    second = _make_handle(allocator, rank, intra_size, pg)
    shard = allocator.allocate(SHARD_BYTES).view(torch.bfloat16)
    output = allocator.allocate(world_size * SHARD_BYTES).view(torch.bfloat16)
    first.register_for_output(output)
    second.register_for_output(output)
    addresses = (shard.data_ptr(), output.data_ptr())

    # Snapshot into ordinary PyTorch storage. suspend() must finish the queued work
    # before releasing the physical memory behind the YCCL tensors.
    rows = output.view(world_size, SHARD_SIZE)
    snapshot = torch.empty_like(rows)
    done = torch.cuda.Event()
    shard.fill_(rank + 1)
    first.all_gather(shard, output)
    snapshot.copy_(rows)
    done.record()
    allocator.suspend()
    assert done.query(), f"Rank {rank}: work still pending after suspend"
    assert not _has_backing_memory(shard)
    assert not _has_backing_memory(output)
    assert torch.equal(snapshot, _expected_rows(world_size, 1, snapshot.device))

    try:
        second.all_gather(shard, output)
    except RuntimeError as error:
        assert "allocator is suspended" in str(error), str(error)
    else:
        raise AssertionError("A handle accepted work while its allocator was suspended")

    allocator.resume()
    assert (shard.data_ptr(), output.data_ptr()) == addresses
    assert _has_backing_memory(shard)
    assert _has_backing_memory(output)

    # The addresses and registrations survive resume. The contents must be written again.
    for offset, handle in ((2, first), (3, second)):
        shard.fill_(rank + offset)
        output.zero_()
        handle.all_gather(shard, output)
        assert torch.equal(rows, _expected_rows(world_size, offset, output.device)), f"Rank {rank}: resume failed"


def test_allocator_teardown_waits_for_pending_work():
    allocator = yccl.Allocator()
    tensor = allocator.allocate(1024)
    observed = torch.empty_like(tensor)
    stream = torch.cuda.Stream()
    done = torch.cuda.Event()

    # Warm up both kernels, the copy, and the event before timing the deletion.
    with torch.cuda.stream(stream):
        torch.cuda._sleep(1)
        tensor.zero_()
        observed.copy_(tensor)
        done.record()
    stream.synchronize()

    # The tensor is the allocator's last owner. Deleting it must finish the queued copy.
    del allocator
    with torch.cuda.stream(stream):
        torch.cuda._sleep(1_000_000_000)
        tensor.fill_(17)
        observed.copy_(tensor)
        done.record()

    assert not done.query(), "Expected pending work before deleting the last tensor"
    del tensor
    assert done.query(), "Allocator teardown returned with work still pending"
    assert torch.all(observed == 17).item(), "Queued copy did not finish correctly"


def test_muon_one_sender_two_receivers(rank, pg):
    allocator = yccl.Allocator()
    handle = yccl.LightHandle(inter_color=0, intra_color=rank, allocator=allocator, pg=pg)
    source = allocator.allocate(2)
    output = allocator.allocate(1)
    handle.register_for_output(output)
    output.fill_(255)

    # Rank 0 sends one byte to each receiver. Ranks 3–7 participate with an empty schema.
    sends = []
    if rank == 0:
        source[0] = 11
        source[1] = 22
        sends = [
            yccl.SchemaSend(
                src_offset=0,
                num_bytes=1,
                dst_rank=1,
                dst_offset=0,
            ),
            yccl.SchemaSend(
                src_offset=1,
                num_bytes=1,
                dst_rank=2,
                dst_offset=0,
            ),
        ]
    schema = yccl.Schema(sends=sends, recv_ranks=[0] if rank in (1, 2) else [])
    handle.muon_all_to_all(source, output, schema)

    expected_byte = {1: 11, 2: 22}.get(rank, 255)
    assert torch.equal(output, torch.full_like(output, expected_byte)), f"Rank {rank}: unexpected Muon output"


def test_muon_send_larger_than_one_gib(rank, world_size, pg):
    assert os.environ.get("YCCL_EXPERIMENTAL_MAX_SENDS") == "2", (
        "Run this test with YCCL_EXPERIMENTAL_MAX_SENDS=2 so Muon can post two RDMA writes per send"
    )
    allocator = yccl.Allocator()
    handle = yccl.LightHandle(inter_color=0, intra_color=rank, allocator=allocator, pg=pg)
    one_gib = 1 << 30
    send_bytes = one_gib + 17
    source = allocator.allocate(send_bytes)
    output = allocator.allocate(send_bytes)
    handle.register_for_output(output)

    # One schema entry requires two RDMA writes. Give the 17-byte tail a distinct
    # value to catch a second write that uses the wrong source or destination offset.
    source[:one_gib].fill_(rank)
    source[one_gib:].fill_(world_size + rank)
    output.fill_(255)
    prev_rank = (rank - 1) % world_size
    schema = yccl.Schema(
        sends=[
            yccl.SchemaSend(
                src_offset=0,
                num_bytes=send_bytes,
                dst_rank=(rank + 1) % world_size,
                dst_offset=0,
            ),
        ],
        recv_ranks=[prev_rank],
    )
    handle.muon_all_to_all(source, output, schema)
    assert torch.all(output[:one_gib] == prev_rank).item(), f"Rank {rank}: first GiB differs"
    assert torch.all(output[one_gib:] == world_size + prev_rank).item(), f"Rank {rank}: 17-byte tail differs"


if __name__ == "__main__":
    with (
        distributed_world("pg") as (rank, world_size, pg),
        patch.dict(os.environ, {"YCCL_EXPERIMENTAL_MULTICAST_PEER_PREFIX": "0"}),
    ):
        assert world_size == 8, "Launch the functional tests with eight ranks"
        test_gpu_to_nic_mapping()
        test_shared_buffers(rank, world_size, intra_size=4, pg=pg)
        test_peer_prefix_requires_multicast(rank, world_size, intra_size=4, pg=pg)
        test_all_gather_writes_to_registered_slice(rank, world_size, intra_size=4, pg=pg)
        test_suspend_resume(rank, world_size, intra_size=4, pg=pg)
        if _multicast_supported():
            test_all_gather_writes_to_registered_slice(rank, world_size, intra_size=4, pg=pg, multicast=True)
            with patch.dict(os.environ, {
                "YCCL_EXPERIMENTAL_USE_MULTICAST_ALL_GATHER": "1",
                "YCCL_EXPERIMENTAL_MULTICAST_PEER_PREFIX": "1",
            }):
                # Four inter ranks exercise both a single local row and a strided remote range.
                test_all_gather_writes_to_registered_slice(rank, world_size, intra_size=2, pg=pg, multicast=True)
                test_suspend_resume(rank, world_size, intra_size=world_size, pg=pg)
        test_allocator_teardown_waits_for_pending_work()
        test_muon_one_sender_two_receivers(rank, pg)
        test_muon_send_larger_than_one_gib(rank, world_size, pg)
