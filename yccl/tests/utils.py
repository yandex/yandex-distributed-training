"""MPI launch helpers for single-host and multi-host YCCL examples.

For the PG frontend, MASTER_ADDR can name a reachable interface on rank 0
(hostname or IP address), and MASTER_PORT can select a fixed rendezvous port.
"""

import os
import socket
from contextlib import contextmanager

from mpi4py import MPI
import torch
import torch.distributed as dist


@contextmanager
def distributed_world(frontend):
    """Select the rank's GPU and yield (rank, world size, optional ProcessGroup)."""
    comm = MPI.COMM_WORLD
    rank, world_size = comm.rank, comm.size
    local_comm = comm.Split_type(MPI.COMM_TYPE_SHARED, key=rank)
    local_rank, local_size = local_comm.rank, local_comm.size
    local_comm.Free()
    torch.cuda.set_device(0 if torch.cuda.device_count() == 1 else local_rank)

    if frontend == "mpi":
        yield rank, world_size, None
        return

    # All ranks connect to the store on rank 0 using the address it announces.
    endpoint = None
    if rank == 0:
        host = os.environ.get("MASTER_ADDR") or ("localhost" if local_size == world_size else socket.getfqdn())
        port = int(os.environ.get("MASTER_PORT", "0"))
        store = dist.TCPStore(host, port, world_size, is_master=True, wait_for_workers=False)
        endpoint = (host, store.port)
    host, port = comm.bcast(endpoint, root=0)
    if rank != 0:
        store = dist.TCPStore(host, port, world_size, is_master=False)

    dist.init_process_group("nccl", store=store, rank=rank, world_size=world_size)
    try:
        yield rank, world_size, dist.group.WORLD
        dist.barrier()
    finally:
        dist.destroy_process_group()
