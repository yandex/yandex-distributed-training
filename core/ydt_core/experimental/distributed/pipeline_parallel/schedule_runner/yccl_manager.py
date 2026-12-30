import torch
import torch.distributed as dist
import yccl

from ydt_core.distributed.yccl.p2p import YcclRecv, YcclSend

from .nccl import p2p_nccl_options

PAGE_SIZE_BYTES = 4096


def align_to_page_size(size: int) -> int:
    residual = size % PAGE_SIZE_BYTES
    return size + (PAGE_SIZE_BYTES - residual) * (residual != 0)


class YCCLManager:
    def __init__(
        self,
        buffer_size_bytes: int,
        pg: dist.ProcessGroup,
        *,
        inter_color: int,
        intra_color: int,
        share_yccl_p2p_buffers: bool = False,
    ) -> None:
        self.buffer_size_bytes = buffer_size_bytes
        self.pg = pg
        self.inter_color = inter_color
        self.intra_color = intra_color
        self.share_yccl_p2p_buffers = share_yccl_p2p_buffers

        self.send_input_buffer: torch.Tensor | None
        self.send_output_buffer: torch.Tensor | None
        self.recv_input_buffer: torch.Tensor | None
        self.recv_output_buffer: torch.Tensor | None

        # The send output and receive input are dummies; other buffers hold data.
        if self.share_yccl_p2p_buffers:
            self.allocator = yccl.Allocator()
            self.send_input_buffer = self.allocator.allocate(
                align_to_page_size(buffer_size_bytes)
            )
            self.send_output_buffer = self.allocator.allocate(align_to_page_size(1))
            self.recv_input_buffer = self.allocator.allocate(align_to_page_size(1))
            self.recv_output_buffer = self.allocator.allocate(
                align_to_page_size(buffer_size_bytes)
            )
        else:
            self.send_input_buffer = None
            self.send_output_buffer = None
            self.recv_input_buffer = None
            self.recv_output_buffer = None

        self.pp_size = dist.get_world_size(self.pg)
        num_handles = self.pp_size * (self.pp_size - 1)
        pp_ranks = dist.get_process_group_ranks(self.pg)
        # YCCL splits this parent twice. In the bundled PyTorch, split_group
        # children alias their parent's backend options, so one handle's split
        # can corrupt later handles. new_group gives every handle independent
        # backend state.
        self.handle_process_groups = [
            dist.new_group(
                ranks=pp_ranks,
                backend="nccl",
                # NCCL only exchanges setup metadata. YCCL transfers the payload via RDMA.
                pg_options=p2p_nccl_options(1),
                use_local_synchronization=True,
                group_desc=f"ydt_pp_yccl_handle_{handle_idx}",
            )
            for handle_idx in range(num_handles)
        ]
        if any(handle_pg is None for handle_pg in self.handle_process_groups):
            raise RuntimeError("A PP rank was excluded from a YCCL handle group")
        handle_cls = yccl.LightHandle if self.share_yccl_p2p_buffers else yccl.Handle
        handle_kwargs = (
            {"allocator": self.allocator} if self.share_yccl_p2p_buffers else {}
        )
        self.handles = [
            handle_cls(
                inter_color=self.inter_color,
                intra_color=self.intra_color,
                all_gather_stages=1,
                pg=handle_pg,
                **handle_kwargs,
            )
            for handle_pg in self.handle_process_groups
        ]
        for handle in self.handles:
            settings = handle.get_runtime_settings()
            settings.host_func_launcher = yccl._C.HostFuncLauncherType.THREAD_BASED
            handle.update_runtime_settings(settings)
            handle.enable_profiling()

        pp_rank = dist.get_rank(self.pg)
        self.sends, self.recvs = self._create_p2p_objects(
            num_handles, pp_rank, self.pp_size
        )

    def _get_handle_index(self, src_rank: int, dst_rank: int) -> int:
        a, b = min(src_rank, dst_rank), max(src_rank, dst_rank)
        pair_index = a * (2 * self.pp_size - a - 1) // 2 + (b - a - 1)
        return 2 * pair_index + (src_rank < dst_rank)

    def _create_p2p_objects(
        self,
        num_handles: int,
        pp_rank: int,
        pp_size: int,
    ) -> tuple[dict[int, YcclSend], dict[int, YcclRecv]]:
        """Create all YcclSend/YcclRecv objects and register the shared buffers.

        register_for_output calls ExchangeBuffersInter (Alltoall collective),
        so all ranks must call it the same number of times on each handle. We
        iterate handles in index order to ensure the collectives match across ranks.
        Handles this rank doesn't participate in ("None" role) still register the
        dummy send_output buffer to keep the output-buffer collectives matched.
        """
        # handle index -> ("send" | "recv", peer_rank); a missing index means this
        # rank is idle on that handle (the "None" role).
        handle_role: dict[int, tuple[str, int]] = {}
        for peer in range(pp_size):
            if peer == pp_rank:
                continue
            handle_role[self._get_handle_index(pp_rank, peer)] = ("send", peer)
            handle_role[self._get_handle_index(peer, pp_rank)] = ("recv", peer)

        shared_buffers: dict[
            str | None, tuple[torch.Tensor | None, torch.Tensor | None]
        ] = {
            "send": (self.send_input_buffer, self.send_output_buffer),
            "recv": (self.recv_input_buffer, self.recv_output_buffer),
            None: (None, self.send_output_buffer),
        }

        sends: dict[int, YcclSend] = {}
        recvs: dict[int, YcclRecv] = {}
        for handle_idx in range(num_handles):
            handle = self.handles[handle_idx]
            role = handle_role.get(handle_idx)
            kind = role[0] if role is not None else None
            input_buffer, output_buffer = (
                shared_buffers[kind] if self.share_yccl_p2p_buffers else (None, None)
            )

            if self.share_yccl_p2p_buffers:
                handle.register_for_output(output_buffer)
            elif kind is None:
                handle.add_muon_output_buffer(1)

            if role is not None and role[0] == "send":
                sends[role[1]] = YcclSend(
                    handle,
                    self.buffer_size_bytes,
                    input_buffer=input_buffer,
                    output_buffer=output_buffer,
                )
            elif role is not None and role[0] == "recv":
                recvs[role[1]] = YcclRecv(
                    handle,
                    self.buffer_size_bytes,
                    input_buffer=input_buffer,
                    output_buffer=output_buffer,
                )

        return sends, recvs

    def get_handle(
        self, src_rank: int, dst_rank: int
    ) -> yccl.Handle | yccl.LightHandle:
        return self.handles[self._get_handle_index(src_rank, dst_rank)]

    def get_send(self, peer_rank: int) -> YcclSend:
        return self.sends[peer_rank]

    def get_recv(self, peer_rank: int) -> YcclRecv:
        return self.recvs[peer_rank]
