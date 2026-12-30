#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda.h>

#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {

struct GreenState {
  int device = -1;
  unsigned int sm_count = 0;
  CUgreenCtx green = nullptr;
  CUcontext context = nullptr;
  CUstream stream = nullptr;
  cublasHandle_t cublas = nullptr;
  CUevent input_ready = nullptr;
  CUevent output_ready = nullptr;
};

GreenState state;
std::mutex state_mutex;

void check_cuda(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) {
    return;
  }
  const char* name = nullptr;
  const char* message = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &message);
  throw std::runtime_error(
      std::string(operation) + " failed: " + (name ? name : "unknown") +
      " (" + (message ? message : "no message") + ")");
}

void check_cublas(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        std::string(operation) + " failed with cublas status " +
        std::to_string(static_cast<int>(status)));
  }
}

class ContextPush {
 public:
  explicit ContextPush(CUcontext context) {
    check_cuda(cuCtxPushCurrent(context), "cuCtxPushCurrent");
  }

  ~ContextPush() {
    CUcontext popped = nullptr;
    cuCtxPopCurrent(&popped);
  }
};

void destroy_locked() {
  if (state.cublas != nullptr) {
    ContextPush guard(state.context);
    cublasDestroy(state.cublas);
    state.cublas = nullptr;
  }
  if (state.stream != nullptr) {
    check_cuda(cuStreamDestroy(state.stream), "cuStreamDestroy");
    state.stream = nullptr;
  }
  if (state.output_ready != nullptr) {
    ContextPush guard(state.context);
    check_cuda(cuEventDestroy(state.output_ready), "cuEventDestroy(output_ready)");
    state.output_ready = nullptr;
  }
  if (state.input_ready != nullptr) {
    check_cuda(cuEventDestroy(state.input_ready), "cuEventDestroy(input_ready)");
    state.input_ready = nullptr;
  }
  if (state.green != nullptr) {
    check_cuda(cuGreenCtxDestroy(state.green), "cuGreenCtxDestroy");
    state.green = nullptr;
  }
  state = GreenState{};
}

std::tuple<std::uint64_t, unsigned int> create(
    int device,
    unsigned int requested_sms) {
  std::lock_guard<std::mutex> lock(state_mutex);
  if (state.green != nullptr) {
    destroy_locked();
  }

  check_cuda(cuInit(0), "cuInit");
  CUdevice cu_device;
  check_cuda(cuDeviceGet(&cu_device, device), "cuDeviceGet");
  check_cuda(
      cuEventCreate(&state.input_ready, CU_EVENT_DISABLE_TIMING),
      "cuEventCreate(input_ready)");

  CUdevResource all_sms{};
  check_cuda(
      cuDeviceGetDevResource(cu_device, &all_sms, CU_DEV_RESOURCE_TYPE_SM),
      "cuDeviceGetDevResource");
  if (requested_sms == 0 || requested_sms > all_sms.sm.smCount) {
    throw std::runtime_error("requested SM count is outside the device range");
  }

  CUdevResource partition{};
  CUdevResource remainder{};
  unsigned int groups = 1;
  check_cuda(
      cuDevSmResourceSplitByCount(
          &partition, &groups, &all_sms, &remainder, 0, requested_sms),
      "cuDevSmResourceSplitByCount");
  if (groups != 1) {
    throw std::runtime_error("CUDA did not return the requested single partition");
  }

  CUdevResourceDesc descriptor = nullptr;
  check_cuda(
      cuDevResourceGenerateDesc(&descriptor, &partition, 1),
      "cuDevResourceGenerateDesc");
  check_cuda(
      cuGreenCtxCreate(
          &state.green,
          descriptor,
          cu_device,
          CU_GREEN_CTX_DEFAULT_STREAM),
      "cuGreenCtxCreate");
  check_cuda(cuCtxFromGreenCtx(&state.context, state.green), "cuCtxFromGreenCtx");
  check_cuda(
      cuGreenCtxStreamCreate(
          &state.stream, state.green, CU_STREAM_NON_BLOCKING, 0),
      "cuGreenCtxStreamCreate");

  CUdevResource actual{};
  check_cuda(
      cuGreenCtxGetDevResource(state.green, &actual, CU_DEV_RESOURCE_TYPE_SM),
      "cuGreenCtxGetDevResource");
  state.device = device;
  state.sm_count = actual.sm.smCount;

  {
    ContextPush guard(state.context);
    check_cuda(
        cuEventCreate(&state.output_ready, CU_EVENT_DISABLE_TIMING),
        "cuEventCreate(output_ready)");
    check_cublas(cublasCreate(&state.cublas), "cublasCreate");
    check_cublas(
        cublasSetStream(state.cublas, reinterpret_cast<cudaStream_t>(state.stream)),
        "cublasSetStream");
  }
  return {
      reinterpret_cast<std::uint64_t>(state.stream),
      state.sm_count,
  };
}

void green_wait_stream(std::uint64_t producer_stream) {
  TORCH_CHECK(state.stream != nullptr, "green context has not been created");
  auto stream = reinterpret_cast<CUstream>(producer_stream);
  check_cuda(cuEventRecord(state.input_ready, stream), "cuEventRecord(input_ready)");
  ContextPush guard(state.context);
  check_cuda(
      cuStreamWaitEvent(state.stream, state.input_ready, 0),
      "cuStreamWaitEvent(green)");
}

void stream_wait_green(std::uint64_t consumer_stream) {
  TORCH_CHECK(state.stream != nullptr, "green context has not been created");
  {
    ContextPush guard(state.context);
    check_cuda(
        cuEventRecord(state.output_ready, state.stream),
        "cuEventRecord(output_ready)");
  }
  auto stream = reinterpret_cast<CUstream>(consumer_stream);
  check_cuda(
      cuStreamWaitEvent(stream, state.output_ready, 0),
      "cuStreamWaitEvent(consumer)");
}

torch::Tensor mm(
    const torch::Tensor& a,
    const torch::Tensor& b,
    bool transpose_a,
    bool transpose_b) {
  TORCH_CHECK(state.green != nullptr, "green context has not been created");
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(a.scalar_type() == torch::kBFloat16, "A must be BF16");
  TORCH_CHECK(b.scalar_type() == torch::kBFloat16, "B must be BF16");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "inputs must be matrices");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "physical inputs must be contiguous");
  TORCH_CHECK(a.get_device() == state.device && b.get_device() == state.device, "wrong device");

  const int64_t m = transpose_a ? a.size(1) : a.size(0);
  const int64_t k_a = transpose_a ? a.size(0) : a.size(1);
  const int64_t k_b = transpose_b ? b.size(1) : b.size(0);
  const int64_t n = transpose_b ? b.size(0) : b.size(1);
  TORCH_CHECK(k_a == k_b, "incompatible GEMM dimensions");
  TORCH_CHECK(
      m <= INT_MAX && n <= INT_MAX && k_a <= INT_MAX,
      "GEMM dimensions exceed cuBLAS int range");

  c10::cuda::CUDAGuard device_guard(a.device());
  auto out = torch::empty({m, n}, a.options());
  const float alpha = 1.0f;
  const float beta = 0.0f;

  // Row-major C = op(A) @ op(B) is the column-major operation
  // C^T = op(B)^T @ op(A)^T with the operands swapped.
  const cublasOperation_t op_first = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_second = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int lda = static_cast<int>(b.size(1));
  const int ldb = static_cast<int>(a.size(1));
  const int ldc = static_cast<int>(n);

  {
    ContextPush guard(state.context);
    check_cublas(
        cublasGemmEx(
            state.cublas,
            op_first,
            op_second,
            static_cast<int>(n),
            static_cast<int>(m),
            static_cast<int>(k_a),
            &alpha,
            b.data_ptr(),
            CUDA_R_16BF,
            lda,
            a.data_ptr(),
            CUDA_R_16BF,
            ldb,
            &beta,
            out.data_ptr(),
            CUDA_R_16BF,
            ldc,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "cublasGemmEx");
  }
  return out;
}

void synchronize() {
  TORCH_CHECK(state.stream != nullptr, "green context has not been created");
  check_cuda(cuStreamSynchronize(state.stream), "cuStreamSynchronize");
}

void destroy() {
  std::lock_guard<std::mutex> lock(state_mutex);
  destroy_locked();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("create", &create);
  module.def("mm", &mm);
  module.def("green_wait_stream", &green_wait_stream);
  module.def("stream_wait_green", &stream_wait_green);
  module.def("synchronize", &synchronize);
  module.def("destroy", &destroy);
}
