# YCCL tests

Run the following commands from the YCCL project directory with YCCL, PyTorch,
MPI and mpi4py installed. On a single host, use GPUs with NVLink and InfiniBand
loopback. Launching with `python3 -m mpi4py` lets MPI abort the job if a rank fails.

## Minimal collectives

```sh
mpirun -np 8 python3 -m mpi4py tests/test_all_gather_minimal.py --intra-size 4
mpirun -np 8 python3 -m mpi4py tests/test_reduce_scatter_minimal.py --intra-size 4
mpirun -np 8 python3 -m mpi4py tests/test_muon_minimal.py
```

All three tests accept `--frontend mpi` (the default) and `--frontend pg`.

Run the same all-gather test with CUDA multicast enabled.

```sh
mpirun -np 8 -x YCCL_EXPERIMENTAL_USE_MULTICAST_ALL_GATHER=1 python3 -m mpi4py tests/test_all_gather_minimal.py --intra-size 4
```

For each multicast case with more than one GPU per intra group, CI uses a
seeded random draw to decide whether to enable the peer prefix. To run a
peer-prefix case with a strided copy, use the following command.

```sh
mpirun -np 8 -x YCCL_EXPERIMENTAL_USE_MULTICAST_ALL_GATHER=1 \
    -x YCCL_EXPERIMENTAL_MULTICAST_PEER_PREFIX=1 \
    python3 -m mpi4py tests/test_all_gather_minimal.py --intra-size 2 --all-gather-stages 1 --dtype bfloat16 --frontend pg
```

## Functional tests

Run on one host with eight GPUs. The suite uses a ProcessGroup, and the
suspend/resume check requires cuda-bindings. The large Muon transfer uses two
RDMA writes per send.

```sh
mpirun -np 8 -x YCCL_EXPERIMENTAL_MAX_SENDS=2 python3 -m mpi4py tests/test_functional.py
```

## 70B-like ReduceScatter

This workload overlaps backward computation with gradient reduction and reports
the RMSE between NCCL and YCCL gradients. It requires FlashAttention.
To upload profiles with `--yt-dir`, install the YTsaurus Python client and set
`YT_PROXY` to your cluster address.

```sh
mpirun -np 8 python3 -m mpi4py tests/test_reduce_scatter_70b_like.py --intra-size 4
```
