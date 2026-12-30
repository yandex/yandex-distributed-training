import argparse
import hashlib
import os
import socket
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yccl
from flash_attn.flash_attn_interface import flash_attn_varlen_func
from mpi4py import MPI


GPU_COUNT = 8


def get_new_param(shape, all_params):
    res = torch.nn.Parameter(
        torch.empty(*shape, dtype=torch.bfloat16, device='cuda')
    )
    torch.nn.init.normal_(res)
    all_params.append(res)
    return res


# This is not intended to be functionally correct. All we care about here
# is that the backward pass runs roughly the same kernels it does in the
# production setup.
def run_transformer_layer(
    hidden_size: int,
    inter_size: int,
    num_heads: int,
    seq_len: int,
    multiquery_groups: int,
    inp: torch.Tensor,
):
    assert inp.shape == (seq_len, hidden_size)
    assert num_heads % multiquery_groups == 0
    assert hidden_size % num_heads == 0

    cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device='cuda')

    # We don't care about the parameters of the LNs, since they are
    # typically reduced separately.
    ln1, ln2 = [
        torch.nn.LayerNorm(
            hidden_size,
            dtype=torch.bfloat16,
            device='cuda'
        )
        for _ in range(2)
    ]

    all_params = []
    q_weight = get_new_param((hidden_size, hidden_size), all_params)
    kv_weight = get_new_param((hidden_size // multiquery_groups * 2, hidden_size), all_params)
    out_weight = get_new_param((hidden_size, hidden_size), all_params)

    attn_inp = ln1(inp)
    head_dim = hidden_size // num_heads
    q_proj = F.linear(attn_inp, q_weight).reshape(seq_len, num_heads, head_dim)
    k_proj, v_proj = [
        tensor.reshape(seq_len, num_heads // multiquery_groups, head_dim)
        for tensor in F.linear(attn_inp, kv_weight).chunk(2, dim=-1)
    ]
    attn_res = flash_attn_varlen_func(
        q=q_proj, k=k_proj, v=v_proj,
        cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
        max_seqlen_q=seq_len, max_seqlen_k=seq_len,
        causal=True,
    )
    attn_out = F.linear(attn_res.reshape(seq_len, hidden_size), out_weight)

    ff1_weight = get_new_param((inter_size, hidden_size), all_params)
    ff2_weight = get_new_param((inter_size, hidden_size), all_params)
    ff3_weight = get_new_param((hidden_size, inter_size), all_params)
    ffn_inp = ln2(inp + attn_inp)
    ffn_out = F.linear(
        F.linear(
            ffn_inp,
            ff1_weight,
        ) * F.gelu(
            F.linear(
                ffn_inp,
                ff2_weight,
            )
        ),
        ff3_weight,
    )

    out = ffn_out + attn_out
    return out, all_params


def align(x, alignment):
    if x % alignment != 0:
        x += alignment - (x % alignment)
    assert x % alignment == 0
    return x


def dist_init(rank, world_size):
    master_hostname = MPI.COMM_WORLD.bcast(socket.getfqdn(), root=0)
    local_rank = rank % GPU_COUNT
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['MASTER_ADDR'] = master_hostname
    os.environ['MASTER_PORT'] = '31338'
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl')


def collect_gradients(rank, world_size, backend, args, yt_client):
    assert backend in ('nccl', 'yccl')

    torch.manual_seed(0xcafebabe + rank)
    # 70B dense parameters.
    hidden_size = 8192
    inter_size = 28672
    num_heads = 64
    seq_len = 8192
    multiquery_groups = 8
    buffer_count = 2

    comm_stream = torch.cuda.Stream(priority=-1)

    yccl_handle = None
    if backend == 'yccl':
        assert world_size % args.intra_size == 0
        yccl_handle = yccl.Handle(
            inter_color=rank % args.intra_size,
            intra_color=rank // args.intra_size,
        )
        yccl_handle.enable_profiling()

    def run_forward():
        all_layer_losses = []
        all_layer_params = []
        for _ in range(args.layer_count):
            layer_inp = torch.randn(seq_len, hidden_size, dtype=torch.bfloat16, device='cuda')
            layer_out, layer_params = run_transformer_layer(
                hidden_size,
                inter_size,
                num_heads,
                seq_len,
                multiquery_groups,
                layer_inp
            )
            all_layer_params.append(layer_params)

            # That doesn't make any sense correctness-wise, we just need some loss for the backward pass.
            target = torch.empty(seq_len, dtype=torch.long, device='cuda').random_(hidden_size)
            all_layer_losses.append(
                F.cross_entropy(layer_out, target)
            )
        return all_layer_params, all_layer_losses

    all_layer_params, all_layer_losses = run_forward()

    first_layer_param_count = sum(p.numel() for p in all_layer_params[0])
    param_count = align(
        first_layer_param_count,
        world_size
    )
    chunk_size = align(param_count // world_size, 16)
    param_count = chunk_size * world_size

    if yccl_handle is not None:
        buffers = [
            yccl_handle.add_reduce_scatter_buffer(param_count)
            for _ in range(buffer_count)
        ]
    else:
        buffers = [
            torch.zeros(param_count, dtype=torch.bfloat16, device='cuda')
            for _ in range(buffer_count)
        ]

    for layer_idx, params in enumerate(all_layer_params):
        assert sum(p.numel() for p in params) == first_layer_param_count

        start_idx = 0
        buffer = buffers[layer_idx % buffer_count]
        for prm in params:
            prm._grad = torch.narrow(buffer, 0, start_idx, prm.numel()).view(prm.shape)
            start_idx += prm.numel()

    def run_iteration():
        for prm in all_layer_params:
            for p in prm:
                p.grad.zero_()
        saved_gradients = torch.empty(args.layer_count, chunk_size, dtype=torch.bfloat16, device='cuda')
        rs_done_events = [
            torch.cuda.Event()
            for _ in range(args.layer_count)
        ]
        for layer_idx, layer_losses in enumerate(all_layer_losses):
            if layer_idx >= buffer_count:
                rs_done_events[layer_idx - buffer_count].wait()

            buffer = buffers[layer_idx % buffer_count]
            buffer.zero_()
            layer_losses.backward(retain_graph=True)
            compute_done = torch.cuda.Event()
            compute_done.record()

            with torch.cuda.stream(comm_stream):
                smol_buffer = torch.narrow(buffer, 0, chunk_size * rank, chunk_size)
                compute_done.wait()
                if yccl_handle is not None:
                    yccl_handle.reduce_scatter(buffer)
                else:
                    torch.distributed.reduce_scatter_tensor(smol_buffer, buffer, async_op=False)
                saved_gradients[layer_idx].copy_(smol_buffer)
                rs_done_events[layer_idx].record()
        torch.cuda.synchronize()
        return saved_gradients

    all_gradients = []
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CUDA,
            torch.profiler.ProfilerActivity.CPU,
        ],
        schedule=torch.profiler.schedule(
            wait=0,
            warmup=args.warmup_iterations,
            active=1,
            repeat=1
        ),
    ) as prof:
        for _ in range(args.warmup_iterations):
            all_gradients.append(run_iteration())
            prof.step()

        all_gradients.append(run_iteration())
        if yccl_handle is not None:
            yccl_handle.process_profiling_events()
        prof.step()

    if yt_client is not None:
        prof_file = f'{backend}_trace_{rank}.json'
        prof.export_chrome_trace(prof_file)
        with open(prof_file, 'rb') as f:
            yt_client.write_file(f'{args.yt_dir}/{prof_file}', f, force_create=True)

        if args.dump_gradients:
            gradient_file = f'{backend}_grads_{rank}.pt'
            torch.save(torch.stack(all_gradients), gradient_file)
            with open(gradient_file, 'rb') as f:
                yt_client.write_file(f'{args.yt_dir}/{gradient_file}', f, force_create=True)

    return all_gradients


def hash_gradients(gradients):
    result = []
    for gg in gradients:
        gg_bytes = gg.cpu().view(dtype=torch.int16).numpy().tobytes()
        result.append(hashlib.sha256(gg_bytes).hexdigest())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--intra-size', type=int, default=2)
    parser.add_argument('--layer-count', type=int, default=10)
    parser.add_argument('--warmup-iterations', type=int, default=1)
    parser.add_argument('--yt-dir', type=str, default=None)
    parser.add_argument('--dump-gradients', action='store_true', default=False)
    args = parser.parse_args()

    yt_client = None
    if args.yt_dir is not None:
        import yt.wrapper as yt

        yt_client = yt.YtClient()

    rank = MPI.COMM_WORLD.Get_rank()
    world_size = MPI.COMM_WORLD.Get_size()

    dist_init(rank, world_size)

    def test_gradients(backend):
        gradients = collect_gradients(rank, world_size, backend, args, yt_client)
        raw_hashes = hash_gradients(gradients)
        hashes = ','.join(raw_hashes)
        print(f'{backend.upper()} gradient hashes for rank #{rank}: {hashes}')
        assert len(set(raw_hashes)) == 1, 'Gradient hash mismatch on rank #{rank}'
        all_hashes = MPI.COMM_WORLD.allgather(hashes)
        if rank == 0:
            full_hash = hashlib.sha256()
            for hh in all_hashes:
                full_hash.update(hh.encode())
            print(f'Full {backend.upper()} hash: {full_hash.hexdigest()}')
        return gradients[-1].cpu().to(torch.float32)

    nccl_gradients = test_gradients('nccl')
    torch.cuda.empty_cache()
    yccl_gradients = test_gradients('yccl')
    torch.cuda.empty_cache()

    rmse = torch.sqrt(torch.mean((nccl_gradients - yccl_gradients) ** 2))
    print(f'RMSE between NCCL and YCCL gradients: {rmse}')
