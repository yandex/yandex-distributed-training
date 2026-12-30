#include <cuda.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <ATen/ThreadLocalState.h>
#include <ATen/record_function.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#ifdef __linux__
#include <pthread.h>
#endif

namespace {

void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}

void check_driver(CUresult result) {
    if (result != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(result, &message);
        throw std::runtime_error(message ? message : "CUDA driver error");
    }
}

// Adapted from YCCL's ThreadBasedHostFuncLauncher. Separate completion storage
// lets a failed worker release queued waits without racing a later GPU write.
class StreamDelay {
public:
    StreamDelay(int device, uintptr_t stream)
        : device_(device), stream_(reinterpret_cast<cudaStream_t>(stream)) {
        check(cudaSetDevice(device_));
        int supported = 0;
        check_driver(cuDeviceGetAttribute(
            &supported, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, device_));
        if (!supported)
            throw std::runtime_error("FakeFSDP CPU delay requires 64-bit CUDA stream memory operations");
        check(cudaHostAlloc(&host_, 2 * sizeof(uint64_t), cudaHostAllocMapped));
        try {
            check(cudaHostGetDevicePointer(&device_ptr_, host_, 0));
            std::atomic_ref<uint64_t>(host_[0]).store(0);
            std::atomic_ref<uint64_t>(host_[1]).store(0);
            thread_ = std::thread([this] { run(); });
#ifdef __linux__
            pthread_setname_np(thread_.native_handle(), "fakefsdp-delay");
#endif
        } catch (...) {
            cudaFreeHost(host_);
            throw;
        }
    }

    ~StreamDelay() {
        try { close(); } catch (...) {}
    }

    void sleep(double seconds, const std::string& label) {
        if (!std::isfinite(seconds) || seconds < 0)
            throw std::invalid_argument("Delay must be finite and nonnegative");
        if (seconds == 0)
            return;
        check(cudaSetDevice(device_));
        cudaStreamCaptureStatus capture;
        check(cudaStreamIsCapturing(stream_, &capture));
        if (capture != cudaStreamCaptureStatusNone)
            throw std::runtime_error("FakeFSDP CPU delay does not support CUDA graph capture");
        std::lock_guard lock(mutex_);
        if (closed_)
            throw std::runtime_error("FakeFSDP CPU delay is closed");
        if (!error_.empty())
            throw std::runtime_error(error_);
        const uint64_t ticket = ++ticket_;
        Job job{ticket, std::chrono::duration<double>(seconds), std::nullopt, {}};
        if (at::hasCallbacks() && at::isRecordFunctionEnabled()) {
            job.profiler_state.emplace();
            job.profile_suffix = label + " [device=" + std::to_string(device_)
                + " stream=" + std::to_string(reinterpret_cast<uintptr_t>(stream_))
                + " target_us=" + std::to_string(seconds * 1e6) + "]";
        }
        jobs_.push_back(std::move(job));
        try {
            check_driver(cuStreamWriteValue64(
                stream_, reinterpret_cast<CUdeviceptr>(device_ptr_), ticket,
                CU_STREAM_WRITE_VALUE_DEFAULT));
            check_driver(cuStreamWaitValue64(
                stream_, reinterpret_cast<CUdeviceptr>(device_ptr_ + 1), ticket,
                CU_STREAM_WAIT_VALUE_GEQ));
        } catch (...) {
            jobs_.pop_back();
            std::atomic_ref<uint64_t>(host_[1]).store(ticket);
            error_ = "Failed to enqueue FakeFSDP CPU delay";
            throw;
        }
        condition_.notify_one();
    }

    void close() {
        {
            std::lock_guard lock(mutex_);
            if (closed_)
                return;
            closed_ = true;
        }
        condition_.notify_one();
        if (thread_.joinable())
            thread_.join();
        check(cudaSetDevice(device_));
        // CPU completion alone does not prove that the GPU consumed the flag.
        const auto result = cudaStreamSynchronize(stream_);
        const auto free_result = cudaFreeHost(host_);
        host_ = nullptr;
        check(result);
        check(free_result);
        if (!error_.empty())
            throw std::runtime_error(error_);
    }

private:
    struct Job {
        uint64_t ticket;
        std::chrono::duration<double> duration;
        std::optional<at::ThreadLocalState> profiler_state;
        std::string profile_suffix;
    };

    void run() noexcept {
        bool failed = false;
        for (;;) {
            Job job;
            {
                std::unique_lock lock(mutex_);
                condition_.wait(lock, [this] { return closed_ || !jobs_.empty(); });
                if (jobs_.empty())
                    return;
                job = std::move(jobs_.front());
                jobs_.pop_front();
            }
            if (!failed) {
                try {
                    std::optional<at::ThreadLocalStateGuard> profiler_guard;
                    if (job.profiler_state)
                        profiler_guard.emplace(*job.profiler_state);
                    {
                        std::string name;
                        std::optional<at::RecordFunction> range;
                        if (job.profiler_state) {
                            name = "FakeFSDP::cpu_ready_wait::" + job.profile_suffix;
                            range.emplace(at::RecordScope::USER_SCOPE);
                            range->before(std::string_view(name));
                        }
                        const auto timeout = std::chrono::steady_clock::now() + std::chrono::hours(1);
                        while (std::atomic_ref<uint64_t>(host_[0]).load() < job.ticket) {
                            if (std::chrono::steady_clock::now() >= timeout)
                                throw std::runtime_error("Timed out waiting for FakeFSDP stream readiness");
                            std::this_thread::yield();
                        }
                    }
                    {
                        std::string name;
                        std::optional<at::RecordFunction> range;
                        if (job.profiler_state) {
                            name = "FakeFSDP::cpu_sleep::" + job.profile_suffix;
                            range.emplace(at::RecordScope::USER_SCOPE);
                            range->before(std::string_view(name));
                        }
                        std::this_thread::sleep_until(std::chrono::steady_clock::now() + job.duration);
                    }
                } catch (const std::exception& exception) {
                    std::lock_guard lock(mutex_);
                    error_ = exception.what();
                    failed = true;
                } catch (...) {
                    std::lock_guard lock(mutex_);
                    error_ = "Unknown FakeFSDP CPU delay worker failure";
                    failed = true;
                }
            }
            std::atomic_ref<uint64_t>(host_[1]).store(job.ticket);
        }
    }

    int device_;
    cudaStream_t stream_;
    uint64_t* host_ = nullptr;
    uint64_t* device_ptr_ = nullptr;
    uint64_t ticket_ = 0;
    std::mutex mutex_;
    std::condition_variable condition_;
    std::deque<Job> jobs_;
    std::thread thread_;
    bool closed_ = false;
    std::string error_;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    pybind11::class_<StreamDelay>(module, "StreamDelay")
        .def(pybind11::init<int, uintptr_t>())
        .def("sleep", &StreamDelay::sleep, pybind11::arg("seconds"), pybind11::arg("label") = "delay",
             pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("close", &StreamDelay::close, pybind11::call_guard<pybind11::gil_scoped_release>());
}
