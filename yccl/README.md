# YCCL

**A GPU collective communication library that doesn't get in the way of your compute kernels.**

YCCL provides AllGather, ReduceScatter and Muon All-to-All for distributed
training with PyTorch on NVIDIA GPU clusters.

## Installation

YCCL uses NVLink within each host and InfiniBand between hosts.
The fabric should sustain all-to-all traffic.

To build from source, install PyTorch, the CUDA Toolkit, a C++20 compiler,
MPI and the RDMA development libraries (`libibverbs` and `libmlx5`).
Set `MPI_HOME` if MPI is installed outside `/usr/local/mpi`.
Build and install YCCL from its source directory.

```sh
python3 -m pip install --no-build-isolation .
```

## Quick Start

| Example | Operation |
| --- | --- |
| [AllGather](tests/test_all_gather_minimal.py) | Gather one shard from each rank into a single tensor. |
| [ReduceScatter](tests/test_reduce_scatter_minimal.py) | Sum BF16 tensors with FP32 accumulation and keep one shard per rank. |
| [Muon All-to-All](tests/test_muon_minimal.py) | Exchange byte ranges between ranks according to a user-defined schema. |

Run the examples from the YCCL directory on one host with eight GPUs,
InfiniBand loopback and `mpi4py` installed.

```sh
mpirun -np 8 python3 -m mpi4py tests/test_all_gather_minimal.py --intra-size 4
mpirun -np 8 python3 -m mpi4py tests/test_reduce_scatter_minimal.py --intra-size 4
mpirun -np 8 python3 -m mpi4py tests/test_muon_minimal.py
```

Each example checks the result on every rank. The first two use groups of
four to exercise both NVLink and InfiniBand. Pass `--frontend pg` to use
a PyTorch ProcessGroup instead of MPI for initialization.
See [Running tests](tests/README.md) for more examples.

## API Overview

### Initialization

An `Allocator` owns GPU memory and InfiniBand registrations. A `LightHandle`
defines a communication group and runs collectives. Multiple handles on the
same GPU can share an allocator.

The example assumes eight visible GPUs per host, one MPI process per GPU
and consecutive ranks within each host.

```python
from mpi4py import MPI
import torch
import yccl

rank = MPI.COMM_WORLD.rank
world_size = MPI.COMM_WORLD.size
gpus_per_host = 8
torch.cuda.set_device(rank % gpus_per_host)

allocator = yccl.Allocator()
handle = yccl.LightHandle(
    inter_color=rank % gpus_per_host,
    intra_color=rank // gpus_per_host,
    allocator=allocator,
)
```

Ranks with the same `intra_color` communicate over NVLink. Ranks with the
same `inter_color` communicate over InfiniBand. An intra group must contain
1, 2, 4 or 8 ranks. In this example, `handle.intra_size` is 8 and
`handle.inter_size` is the number of hosts.

By default, the handle uses `MPI_COMM_WORLD` for initialization. Pass a
PyTorch ProcessGroup as `pg` to use that group instead.

### Communication buffers

Allocate buffers in bytes, then view them as PyTorch tensors of the desired
dtype. Register the output once and reuse both buffers across iterations.

```python
shard_bytes = 1024 * 1024 * torch.bfloat16.itemsize
shard = allocator.allocate(shard_bytes).view(torch.bfloat16)
output = allocator.allocate(world_size * shard_bytes).view(torch.bfloat16)
handle.register_for_output(output)

shard.fill_(rank)
handle.all_gather(shard, output)
torch.cuda.synchronize()
```

- Use contiguous tensors from the handle's allocator. A shorter prefix of a
  registered output is valid if its starting address stays the same.
- All ranks must create handles, register outputs and destroy handles in the same order.
- Serialize calls on each handle. Collectives use the current CUDA stream.
  Order work across streams with events or synchronization, including when
  handles share buffers. Wait for queued work to finish before destroying a handle.
- For ReduceScatter, register both the BF16 data buffer and a separate scratch
  region of at least `shard_bytes * handle.inter_size` bytes. Their byte ranges
  must be disjoint. See the [ReduceScatter example](tests/test_reduce_scatter_minimal.py).

### Suspending and resuming allocations

`allocator.suspend()` frees GPU memory for all handles sharing the allocator.
`allocator.resume()` restores addresses and registrations. **Reinitialize
inputs after resuming** because suspension discards tensor contents.
Call both methods in the same order on all ranks. Do not access suspended
buffers or launch work during a transition.

### Profiling

Enable profiling per handle. Process events after the collective completes
and before the PyTorch profiler stops recording. For a long-running job,
drain the handle's events regularly to keep them from accumulating.

```python
handle.enable_profiling()

with torch.profiler.profile() as prof:
    handle.all_gather(shard, output)
    torch.cuda.synchronize()
    handle.process_profiling_events()

prof.export_chrome_trace(f"trace_{rank}.json")
```

In the trace, inspect the `Backend` field of `All-to-all` to identify the
collective. Compare `All-to-all wait` and `All-to-all send`. If waiting
dominates, check `last_peer_to_wait` to see which peer was ready last.

Set `enable_raw_profiling=True` for per-peer send, receive and signaling
events. To process events on the current CUDA stream, call
`handle.process_profiling_events_on_stream()` and let the stream finish
before stopping the profiler.

See [profiling ReduceScatter during backward](tests/test_reduce_scatter_70b_like.py)
for an example with a profiler schedule.

## Recommended Settings

### AllGather

For `handle.intra_size == 8`, start with one of these configurations.

| Setting | Unicast | CUDA multicast |
| --- | --- | --- |
| `YCCL_EXPERIMENTAL_USE_MULTICAST_ALL_GATHER` | `0` | `1` |
| `all_gather_stages` | `8` | `handle.inter_size` |
| `all_gather_send_stages` | `None` (follows receive stages) | `4` or `8` |

Set the multicast variable on all ranks before registering outputs.
By default, groups without multicast support fall back to peer copies.
Explicitly requesting the peer prefix requires multicast support in every
multi-GPU intra group.

### ReduceScatter

We recommend the low-contention kernel for gradient reduction. The backward
pass is often compute-bound, so reducing contention with compute kernels
can improve step time even if ReduceScatter takes longer in isolation.

```python
settings = handle.get_runtime_settings()
settings.use_low_contention_reduce_scatter = True
handle.update_runtime_settings(settings)
```

We recommend **128-byte alignment** for buffer addresses and per-rank shard
sizes (64 BF16 elements). The required alignment is **16 bytes**
(`yccl.kPackAlignment`, 8 BF16 elements).

## Configuration

### Runtime settings

Change settings only after all queued work on the handle has finished.
The defaults below assume no environment overrides.

| Setting | Default | Effect |
| --- | --- | --- |
| `all_gather_stages` | `1` | Controls how often received shards are distributed within the intra group. |
| `all_gather_send_stages` | Follows `all_gather_stages` | Limits outstanding sends to `ceil(inter_size / all_gather_send_stages)`. Assign `None` to follow the receive stage count again. |
| `use_low_contention_reduce_scatter` | `False` | Selects the low-contention kernel. For `intra_size > 1`, it allocates an extra temporary buffer per GPU equal in size to the full input tensor. |
| `host_func_launcher` | `VANILLA` | Selects how YCCL runs CPU communication tasks. |
| `enable_raw_profiling` | `False` | Adds per-peer events to traces when profiling is enabled. |

Both stage counts are also `LightHandle` constructor arguments. YCCL clamps
them to `[1, inter_size]`. Use the same receive stage count throughout an intra group.

### Host function launchers

`yccl.HostFuncLauncherType.VANILLA` runs communication tasks in CUDA host
functions. `yccl.HostFuncLauncherType.THREAD_BASED` runs them on a worker thread.

If native GPUDirect RDMA write ordering is below `OWNER`, use `THREAD_BASED`
with host flush support. In this case, `VANILLA` or a device without host
flush support triggers a warning because the owning GPU may see stale data.
Host flush covers only the owning GPU.

### Environment variables

#### NIC selection

Inspect the InfiniBand device assignment before creating an allocator or
initializing distributed communication.

```python
import torch
import yccl

mapping = yccl.get_gpu_to_nic_mapping()
# e.g. {'GPU-12345678-1234-5678-90ab-123456789abc': 'mlx5_0'}
```

Keys are the `GPU-...` UUIDs of GPUs visible to the CUDA runtime. YCCL uses
NVML to look up each physical GPU by PCI bus ID. This requires NVML access
to each GPU and does not distinguish MIG instances on the same GPU.

`NET_AFFINITY` still uses local CUDA ordinals. With `CUDA_VISIBLE_DEVICES=7,6`
and `NET_AFFINITY=mlx5_0:mlx5_1`, the UUID of GPU 7 maps to `mlx5_0` and
the UUID of GPU 6 maps to `mlx5_1`.

The query returns an empty dictionary if no GPUs are visible and raises if
selection fails for any visible GPU. It does not open IB devices or check port state.

The query and the `Allocator` constructor use the same settings.

| Variable | Default | Effect |
| --- | --- | --- |
| `NET_AFFINITY` | Unset | Assigns NICs by CUDA ordinal, e.g. `mlx5_0:mlx5_1`. An explicit assignment overrides automatic selection for that GPU. |
| `YCCL_EXPERIMENTAL_NIC_RE` | `mlx.*` | Filters NICs on the GPU's NUMA node by full name using a C++ ECMAScript regex, e.g. `mlx5_[0-3]`. |
| `YCCL_ENSURE_BALANCED_NIC_LOAD` | `1` | Requires an even split of GPUs across equally close NICs in each topology group. Set to `0` to allow uneven assignments. |
| `YCCL_EXPERIMENTAL_DISABLE_ACCESSIBLE_GPU_TOPOLOGY` | `0` | Set to `1` to exclude GPUs hidden by the CUDA mask from topology discovery. |

#### Communication

| Variable | Default | Effect |
| --- | --- | --- |
| `YCCL_IB_TIMEOUT` | `20` | InfiniBand queue pair timeout exponent, set at handle creation. |
| `YCCL_EXPERIMENTAL_MAX_SENDS` | `1` | Maximum RDMA writes per peer transfer, set at handle creation. Muon needs one write per GiB or fraction thereof. |
| `YCCL_EXPERIMENTAL_USE_MULTICAST_ALL_GATHER` | `0` | Requests CUDA multicast for intra-group AllGather at output registration. |
| `YCCL_EXPERIMENTAL_MULTICAST_PEER_PREFIX` | `0` | Set to `1` before output registration to require a peer prefix on logical CUDA device 0. Requires multicast AllGather. |

For multicast, assign a distinct GPU to each intra rank. Register outputs
at the start of their allocations. Within an intra group, registered lengths
must match and backing allocations must have the same size, a multiple of
the CUDA multicast granularity. Invalid layouts or setup failures cause
registration to fail on all ranks. With `TORCH_CPP_LOG_LEVEL=INFO`, look for
`YCCL AG multicast enabled` on local rank zero.

On H100, the peer prefix can speed up multicast from logical device 0,
including when each worker sees only one GPU. YCCL maps an existing peer
output before the multicast address and skips that mapping with a 2D copy
offset. This uses extra virtual address space and page tables without
allocating another output buffer. Copy engine selection depends on the CUDA
driver. In groups with multiple GPUs, requesting a prefix without multicast
support or with multicast disabled fails registration on all ranks. The same
applies if either mapping fails. CUDA copy errors propagate to the caller.
Groups with a single GPU ignore the flag.

#### Initial runtime settings

Set these variables before creating a handle to override its initial settings.

| Environment variable | Runtime setting |
| --- | --- |
| `YCCL_EXPERIMENTAL_USE_LOW_CONTENTION_REDUCE_SCATTER=1` | `use_low_contention_reduce_scatter = True` |
| `YCCL_EXPERIMENTAL_USE_THREAD_BASED_HOST_FUNC_LAUNCHER=1` | `host_func_launcher = yccl.HostFuncLauncherType.THREAD_BASED` |
| `YCCL_EXPERIMENTAL_ENABLE_RAW_PROFILING=1` | `enable_raw_profiling = True` |

## Integrations

### YaFSDP

For BF16 training with [YaFSDP](https://github.com/yandex/YaFSDP), initialize MPI
and pass a valid `model_parallel_process_group` to the
[`YaFSDP` constructor](https://github.com/yandex/YaFSDP/blob/5b3ed7899e0ad601adb813f2a93dca217701d8c0/ya_fsdp/ya_fsdp.py#L140-L196).

- Set `use_yccl=True` for parameter AllGather.
- Also set `bit16_reduce_scatter=True` for gradient ReduceScatter.
- Pass `profile=True` to include YCCL events in PyTorch traces.

YaFSDP handles layer normalization parameters separately. HPZ is incompatible with YCCL.
