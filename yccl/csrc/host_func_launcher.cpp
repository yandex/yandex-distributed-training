#include "host_func_launcher.h"

#include "safe_wrappers.h"

#include <c10/util/Exception.h>
#include <c10/util/Logging.h>

#include <memory>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <thread>
#include <optional>
#include <atomic>


namespace yccl {

namespace {

template <typename T>
class blocking_queue
{
private:
    std::mutex              d_mutex;
    std::condition_variable d_condition;
    std::deque<T>           d_queue;
public:
    void push(T const& value) {
        {
            std::unique_lock<std::mutex> lock(this->d_mutex);
            d_queue.push_front(value);
        }
        this->d_condition.notify_one();
    }
    T pop() {
        std::unique_lock<std::mutex> lock(this->d_mutex);
        this->d_condition.wait(lock, [this]{ return !this->d_queue.empty(); });
        T rc(std::move(this->d_queue.back()));
        this->d_queue.pop_back();
        return rc;
    }
};


class VanillaHostFuncLauncher : public IHostFuncLauncher {
public:
    void launch(cudaStream_t stream, cudaHostFn_t fn, void* data) override {
        CUDA_OR_DIE(cudaLaunchHostFunc(stream, fn, data));
    }
};

class ThreadBasedHostFuncLauncher : public IHostFuncLauncher {
public:
    explicit ThreadBasedHostFuncLauncher(bool flush_gpudirect_writes)
        : flush_gpudirect_writes_(flush_gpudirect_writes) {
        // TODO: assert aligned?
        CUDA_OR_DIE(cudaHostAlloc(&seq_num_host_, sizeof(int64_t), cudaHostAllocMapped));
        CUDA_OR_DIE(cudaHostGetDevicePointer(&seq_num_device_, seq_num_host_, 0));

        if (flush_gpudirect_writes_) {
            // The runtime calls above establish the context even if the caller
            // has not allocated a CUDA tensor yet.
            CUDA_DRIVER_OR_DIE(cuCtxGetCurrent(&cuda_context_));
            TORCH_CHECK(cuda_context_ != nullptr, "GPUDirect RDMA flush requires a current CUDA context.");
        }

        std::atomic_ref<int64_t>(*seq_num_host_).store(0);
        outside_value_ = 0;
        thread_ = std::thread([this] () { this->Run(); });
    }

private:
    void launch(cudaStream_t stream, cudaHostFn_t fn, void* data) override {
        TORCH_CHECK(!error_.load(), "Error occured while running host func.");

        ++outside_value_;
        CUDA_DRIVER_OR_DIE(cuStreamWriteValue64(stream, reinterpret_cast<CUdeviceptr>(seq_num_device_), outside_value_, CU_STREAM_WAIT_VALUE_GEQ));
        queue_.push([this, fn, data, value_to_wait = outside_value_] () {
            // TODO: better exception handling?
            try {
                while (std::atomic_ref<int64_t>(*seq_num_host_).load() != value_to_wait) {
                }
                fn(data);
                if (flush_gpudirect_writes_) {
                    // CUDA contexts are thread-local. Make received RDMA writes visible
                    // to the owner GPU before allowing its stream to continue.
                    CUDA_DRIVER_OR_DIE(cuCtxSetCurrent(cuda_context_));
                    CUDA_DRIVER_OR_DIE(cuFlushGPUDirectRDMAWrites(
                        CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                        CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER));
                }
                std::atomic_ref<int64_t>(*seq_num_host_).fetch_add(1);
            } catch (const std::exception& ex) {
                LOG(ERROR) << "Exception in host function: " << ex.what();
                error_.store(true);
            } catch(...) {
                LOG(ERROR) << "Unexpected exception in host function";
                error_.store(true);
            }
        });

        ++outside_value_;
        CUDA_DRIVER_OR_DIE(cuStreamWaitValue64(stream, reinterpret_cast<CUdeviceptr>(seq_num_device_), outside_value_, CU_STREAM_WAIT_VALUE_GEQ));
    }

    void Run() {
        while (!error_.load()) {
            auto func = queue_.pop();
            if (!func.has_value()) {
                break;
            }
            func.value()();
        }
    }

    ~ThreadBasedHostFuncLauncher() {
        // Avoiding exceptions in destructors
        try {
            queue_.push(std::nullopt);
            thread_.join();
            CUDA_OR_DIE(cudaFreeHost(this->seq_num_host_));
        } catch (const std::exception& ex) {
            LOG(ERROR) << "Exception when destroying a YCCL handle: " << ex.what();
        } catch (...) {
            LOG(ERROR) << "Unexpected exception when destroying a YCCL handle";
        }
    }

    blocking_queue<std::optional<std::function<void()>>> queue_;
    std::thread thread_;

    int64_t outside_value_;
    int64_t* seq_num_host_;
    int64_t* seq_num_device_;
    std::atomic<bool> error_ = false;
    const bool flush_gpudirect_writes_;
    CUcontext cuda_context_ = nullptr;

};

}  // namespace

std::unique_ptr<IHostFuncLauncher> MakeVanillaHostFuncLauncher() {
    return std::unique_ptr<IHostFuncLauncher>(new VanillaHostFuncLauncher());
}

std::unique_ptr<IHostFuncLauncher> MakeThreadBasedHostFuncLauncher(bool flush_gpudirect_writes) {
    return std::unique_ptr<IHostFuncLauncher>(new ThreadBasedHostFuncLauncher(flush_gpudirect_writes));
}

}  // namespace yccl
