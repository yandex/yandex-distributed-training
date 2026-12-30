#include <torch/extension.h>

#include "ATen/ATen.h"
#include "ATen/cuda/CUDAContext.h"
#include "ATen/cuda/DeviceUtils.cuh"
#include "c10/cuda/CUDAException.h"

#include "block_reduce.cu"

template <typename scalar_t> __global__
void cross_entropy_backward_cuda_kernel(
    scalar_t* __restrict__ logits,
    const scalar_t* __restrict__ logits_max,
    const float* __restrict__ logsumexp,
    const long* __restrict__ targets,
    const bool* __restrict__ is_target_in_vocab_part,
    const float* __restrict__ grad_output,
    const size_t rows, const size_t cols) {

    const size_t idx = (size_t)blockDim.x * blockIdx.x + threadIdx.x;
    const size_t stride = (size_t)blockDim.x * gridDim.x;

    for (size_t i = idx; i < rows * cols; i += stride) {
        size_t row = i / cols;
        size_t col = i % cols;
        float prob = __expf((float)logits[i] - (float)logits_max[row] - logsumexp[row]);
        if (is_target_in_vocab_part[row] && targets[row] == col) {
            prob -= 1.0f;
        }
        logits[i] = (scalar_t)(grad_output[row] * prob);
    }
}

void cross_entropy_backward_cuda(
    torch::Tensor logits,
    const torch::Tensor logits_max,
    const torch::Tensor logsumexp,
    const torch::Tensor targets,
    const torch::Tensor is_target_in_vocab_part,
    const torch::Tensor grad_output) {

    auto stream = at::cuda::getCurrentCUDAStream().stream();

    const size_t rows = logits.size(0);
    const size_t cols = logits.size(1);

    const int threads = 1024;
    const dim3 blocks((cols*rows + threads - 1) / threads, 1);

    AT_DISPATCH_REDUCED_FLOATING_TYPES(logits.scalar_type(), "softmax_inplace_cuda", ([&] {
        cross_entropy_backward_cuda_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            logits.data_ptr<scalar_t>(),
            logits_max.data_ptr<scalar_t>(),
            logsumexp.data_ptr<float>(),
            targets.data_ptr<long>(),
            is_target_in_vocab_part.data_ptr<bool>(),
            grad_output.data_ptr<float>(),
            rows,
            cols
        );
    }));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t> __global__
void sum_exp_minus_max_kernel(
    const scalar_t* __restrict__ logits,
    const scalar_t* __restrict__ maxes,
    float* __restrict__ out,
    const size_t rows,
    const size_t cols,
    const float temperature) {

    for (size_t row_idx = blockIdx.x; row_idx < rows; row_idx += gridDim.x) {
        auto* row = logits + row_idx * cols;
        auto row_max = maxes[row_idx];

        float thread_sum = 0;

        size_t startIndex = threadIdx.x;
        for (size_t valueIdx = startIndex; valueIdx < cols; valueIdx += blockDim.x) {
            thread_sum += __expf(((float)row[valueIdx] - (float)row_max) / temperature);
        }
        out[row_idx] = BlockReduceSum<float>(thread_sum);
    }
}

void sum_exp_minus_max(
    const torch::Tensor logits,
    const torch::Tensor maxes,
    torch::Tensor out,
    const float temperature) {

    auto stream = at::cuda::getCurrentCUDAStream().stream();

    const size_t rows = logits.size(0);
    const size_t cols = logits.size(1);

    const int threads = 1024;
    const auto n_blocks = rows;

    AT_DISPATCH_REDUCED_FLOATING_TYPES(logits.scalar_type(), "softmax_inplace_cuda", ([&] {
        sum_exp_minus_max_kernel<scalar_t><<<n_blocks, threads, 0, stream>>>(
            logits.data_ptr<scalar_t>(),
            maxes.data_ptr<scalar_t>(),
            out.data_ptr<float>(),
            rows,
            cols,
            temperature
        );
    }));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
