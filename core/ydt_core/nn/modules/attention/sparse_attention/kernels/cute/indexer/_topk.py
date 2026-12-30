# mypy: disable-error-code="assignment,attr-defined,import-untyped,operator"
# CuTe specializes tensor ranks and scalar types that its Python annotations leave as unions.
import cutlass as cl
import cutlass.cute as cute
import torch
from cudnn.deepseek_sparse_attention.indexer_top_k.api import IndexerTopK as Base
from cudnn.deepseek_sparse_attention.indexer_top_k.indexer_top_k_decode_varlen import (
    IndexerTopKKernelVarlenDecode,
    launch_topk_kernel,
)

from .validation import TOPK_THREADS_PER_CTA

SMEM_COLUMNS = 4096


class RouteTopKKernel(IndexerTopKKernelVarlenDecode):  # type: ignore[misc]
    @cute.jit
    def to_coarse_key(self, x: cl.Float32) -> cl.Uint8:
        # Reserve bins for negative weighted scores. cuDNN refines the cutoff in FP32.
        bucket = cl.Int32(
            min(
                max(x * cl.Float32(self.coarse_scale) + cl.Float32(64), cl.Float32(0)),
                cl.Float32(255),
            )
        )
        return cl.Uint8(255 - bucket)


class RouteTopK(Base):  # type: ignore[misc]
    def compile(self, *, coarse_scale: float, max_columns: int, copy_bits: int) -> None:
        width = cute.sym_int(divisibility=copy_bits // 32)
        rows = cute.sym_int()
        fake = cute.runtime.make_fake_compact_tensor
        inp = fake(cl.Float32, (rows, width), stride_order=(1, 0), assumed_align=32)
        buf = fake(cl.Int32, (rows, 2, width), stride_order=(2, 1, 0), assumed_align=32)
        lengths = fake(cl.Int32, (rows,), stride_order=(0,))
        out = cute.runtime.make_fake_tensor(
            cl.Int32,
            (cute.sym_int(64), self.top_k),
            (self.top_k, 1),
            # A chunk may start at any row of the packed output.
            assumed_align=16 if self.top_k % 4 == 0 else 4,
        )
        kernel = RouteTopKKernel(
            cl.Float32,
            max_columns,
            self.top_k,
            num_copy_bits=copy_bits,
            return_val=False,
            large_occupancy=True,
            tie_break=1,
        )
        kernel.coarse_scale = coarse_scale
        kernel.indexer_topk_smem_input_size = SMEM_COLUMNS
        kernel.enable_gmem_store = (
            kernel.max_num_cols > kernel.indexer_topk_smem_input_size
        )
        kernel.indexer_topk_max_k = self.top_k
        major, minor = torch.cuda.get_device_capability(self.input_desc.device)
        # On Hopper wider rows benefit from cuDNN's full CTA. Small rows
        # and Blackwell use the smaller block to keep more rows resident.
        if major != 9 or not kernel.enable_gmem_store:  # noqa: PLR2004
            kernel.num_threads_per_cta = TOPK_THREADS_PER_CTA
        self._compiled_kernel = cute.compile(
            kernel,
            inp,
            None,
            buf,
            None,
            lengths,
            out,
            None,
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=f"--enable-tvm-ffi --gpu-arch sm_{major}{minor}a",
        )

    def execute(
        self,
        scores: torch.Tensor,
        lengths: torch.Tensor,
        *,
        out_indices: torch.Tensor,
        workspace: torch.Tensor,
    ) -> torch.Tensor:
        rows, width = scores.shape
        buf = workspace[: rows * width * 8].view(torch.int32).view(rows, 2, width)
        launch_topk_kernel(
            self._compiled_kernel, scores, lengths, out_indices, None, buf, self.next_n
        )
        return out_indices
