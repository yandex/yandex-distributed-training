// PyBind11 bindings for cross_entropy_utils CUDA kernels
#include <torch/extension.h>

void cross_entropy_backward_cuda(
    torch::Tensor logits,
    const torch::Tensor logits_max,
    const torch::Tensor logsumexp,
    const torch::Tensor targets,
    const torch::Tensor is_target_in_vocab_part,
    const torch::Tensor grad_output);

void sum_exp_minus_max(
    const torch::Tensor logits,
    const torch::Tensor maxes,
    torch::Tensor out,
    const float temperature);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("cross_entropy_backward", &cross_entropy_backward_cuda, "In-place logits update (CUDA)");
    m.def("sum_exp_minus_max", &sum_exp_minus_max, "sum exp for CE in float");
}
