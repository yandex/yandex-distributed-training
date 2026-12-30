#include "pg_frontend_comm.h"
#include <c10/util/Exception.h>
#include <c10/util/Logging.h>
#include <c10/cuda/CUDAFunctions.h>
#include <algorithm>
#include <cstring>
#include <type_traits>
#include <unordered_set>

namespace yccl {

namespace {

class LocalFrontendComm final : public IFrontendComm {
public:
    int GetRank() const override { return 0; }
    int GetSize() const override { return 1; }

    void Allgather(const void* send_buf, size_t send_count,
                   void* recv_buf, size_t recv_count) override {
        TORCH_CHECK(send_count == recv_count,
                    "LocalFrontendComm::Allgather requires send_count == recv_count");
        if (send_count != 0) {
            std::memmove(recv_buf, send_buf, send_count);
        }
    }

    void Alltoall(const void* send_buf, size_t send_count,
                  void* recv_buf, size_t recv_count) override {
        TORCH_CHECK(send_count == recv_count,
                    "LocalFrontendComm::Alltoall requires send_count == recv_count");
        if (send_count != 0) {
            std::memmove(recv_buf, send_buf, send_count);
        }
    }

    void Barrier() override {}

    std::unique_ptr<IFrontendComm> Split(int, int) override {
        return std::make_unique<LocalFrontendComm>();
    }
};

}  // namespace

// Concept to detect if ProcessGroup has splitGroup method (multi-argument version)
template<typename PG>
concept HasSplitGroup = requires(PG& pg, std::vector<int> ranks) {
    { pg.splitGroup(ranks, std::nullopt, std::nullopt, std::nullopt, std::nullopt) }
        -> std::convertible_to<c10::intrusive_ptr<c10d::ProcessGroup>>;
};

// Helper function templates with requires for calling splitGroup
template<typename PG>
    requires HasSplitGroup<PG>
auto CallSplitGroup(const c10::intrusive_ptr<PG>& pg, const std::vector<int>& ranks)
    -> c10::intrusive_ptr<c10d::ProcessGroup>
{
    return pg->splitGroup(ranks, std::nullopt, std::nullopt, std::nullopt, std::nullopt);
}

template<typename PG>
    requires (!HasSplitGroup<PG>)
auto CallSplitGroup(const c10::intrusive_ptr<PG>& pg, const std::vector<int>& ranks)
    -> c10::intrusive_ptr<c10d::ProcessGroup>
{
    assert(false);  // Properly checked in constructor
    return nullptr;  // Unreachable
}

ProcessGroupFrontendComm::ProcessGroupFrontendComm(
    c10::intrusive_ptr<c10d::ProcessGroup> pg
)
    : pg_(std::move(pg))
    , rank_(0)
    , size_(0)
    , device_(torch::kCUDA, c10::cuda::current_device())
{
    TORCH_CHECK(pg_ != nullptr, "ProcessGroup cannot be nullptr");
    rank_ = pg_->getRank();
    size_ = pg_->getSize();
    TORCH_CHECK(torch::cuda::is_available(),
                "CUDA must be available for ProcessGroupFrontendComm");

    // Check if splitGroup is available
    if constexpr (!HasSplitGroup<c10d::ProcessGroup>) {
        TORCH_CHECK(
            false,
            "ProcessGroup::splitGroup() is not available in this PyTorch version. "
            "ProcessGroup frontend cannot be used with YCCL. "
            "Please use MPI frontend instead or upgrade PyTorch to a version with splitGroup support."
        );
    }
}

// Older PyTorch headers used for MPI-only builds may lack ProcessGroup::shutdown().
template<typename PG>
static void ShutdownSplitGroup(PG& pg) {
    if constexpr (requires { pg.shutdown(); }) {
        pg.shutdown();
    }
}

ProcessGroupFrontendComm::~ProcessGroupFrontendComm() {
    if (owns_split_group_) {
        try {
            ShutdownSplitGroup(*pg_);
        } catch (const std::exception& ex) {
            LOG(ERROR) << "Failed to shut down YCCL process subgroup: " << ex.what();
        } catch (...) {
            LOG(ERROR) << "Unknown error shutting down YCCL process subgroup";
        }
    }
}

int ProcessGroupFrontendComm::GetRank() const {
    return rank_;
}

int ProcessGroupFrontendComm::GetSize() const {
    return size_;
}

torch::Tensor ProcessGroupFrontendComm::CreateGpuTensorFromCpu(
    const void* cpu_data,
    size_t count
) {
    // Create CPU tensor wrapping the data
    auto cpu_tensor = torch::from_blob(
        const_cast<void*>(cpu_data),
        {static_cast<int64_t>(count)},
        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU)
    );

    // Copy to GPU
    return cpu_tensor.to(device_, /*non_blocking=*/false);
}

void ProcessGroupFrontendComm::CopyGpuTensorToCpu(
    const torch::Tensor& gpu_tensor,
    void* cpu_data,
    size_t count
) {
    // Create CPU tensor wrapping the output buffer
    auto cpu_tensor = torch::from_blob(
        cpu_data,
        {static_cast<int64_t>(count)},
        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU)
    );

    // Copy from GPU to CPU
    cpu_tensor.copy_(gpu_tensor, /*non_blocking=*/false);
}

void ProcessGroupFrontendComm::Allgather(
    const void* send_buf,
    size_t send_count,
    void* recv_buf,
    size_t recv_count
) {
    TORCH_CHECK(
        send_count == recv_count,
        "ProcessGroupFrontendComm::Allgather requires send_count == recv_count"
    );

    // Copy input to GPU
    auto send_tensor_gpu = CreateGpuTensorFromCpu(send_buf, send_count);

    // Allocate GPU tensor for receive
    auto recv_tensor_gpu = torch::empty(
        {static_cast<int64_t>(recv_count * size_)},
        torch::TensorOptions().dtype(torch::kUInt8).device(device_)
    );

    // Split recv_tensor into list for allgather
    // ProcessGroup::allgather expects vector<vector<Tensor>>
    std::vector<std::vector<torch::Tensor>> recv_list_outer;
    std::vector<torch::Tensor> recv_list_inner;
    for (int i = 0; i < size_; ++i) {
        recv_list_inner.push_back(
            recv_tensor_gpu.slice(0, i * recv_count, (i + 1) * recv_count)
        );
    }
    recv_list_outer.push_back(recv_list_inner);

    std::vector<torch::Tensor> send_list = {send_tensor_gpu};

    // Perform allgather and wait for completion
    auto work = pg_->allgather(recv_list_outer, send_list);
    work->wait();

    // Copy result back to CPU
    CopyGpuTensorToCpu(recv_tensor_gpu, recv_buf, recv_count * size_);
}

void ProcessGroupFrontendComm::Alltoall(
    const void* send_buf,
    size_t send_count,
    void* recv_buf,
    size_t recv_count
) {
    TORCH_CHECK(
        send_count == recv_count,
        "ProcessGroupFrontendComm::Alltoall requires send_count == recv_count"
    );

    // Copy input to GPU
    auto send_tensor_gpu = CreateGpuTensorFromCpu(send_buf, send_count * size_);

    // Allocate GPU tensor for receive
    auto recv_tensor_gpu = torch::empty(
        {static_cast<int64_t>(recv_count * size_)},
        torch::TensorOptions().dtype(torch::kUInt8).device(device_)
    );

    // Split into per-rank chunks
    std::vector<torch::Tensor> send_list;
    std::vector<torch::Tensor> recv_list;

    for (int i = 0; i < size_; ++i) {
        send_list.push_back(
            send_tensor_gpu.slice(0, i * send_count, (i + 1) * send_count)
        );
        recv_list.push_back(
            recv_tensor_gpu.slice(0, i * recv_count, (i + 1) * recv_count)
        );
    }

    // Perform alltoall and wait
    auto work = pg_->alltoall(recv_list, send_list);
    work->wait();

    // Copy result back to CPU
    CopyGpuTensorToCpu(recv_tensor_gpu, recv_buf, recv_count * size_);
}

void ProcessGroupFrontendComm::Barrier() {
    auto work = pg_->barrier();
    work->wait();
}

std::unique_ptr<IFrontendComm> ProcessGroupFrontendComm::Split(int color, int key) {
    // Structure to exchange color/key information
    struct ColorKeyRank {
        int color;
        int key;
        int rank;
    };

    // Prepare our data
    ColorKeyRank my_data{color, key, rank_};
    std::vector<ColorKeyRank> all_data(size_);

    // Use Allgather to exchange color/key from all ranks
    Allgather(&my_data, sizeof(ColorKeyRank), all_data.data(), sizeof(ColorKeyRank));

    std::unordered_set<int> colors;
    for (const auto& data : all_data) {
        colors.insert(data.color);
    }
    // splitGroup is collective on the parent: mixed partitions must not bypass
    // it on just their singleton ranks.
    if (colors.size() == all_data.size()) {
        return std::make_unique<LocalFrontendComm>();
    }

    // Find all ranks with matching color and sort by key
    std::vector<std::pair<int, int>> matching_ranks;  // (key, rank)
    for (const auto& data : all_data) {
        if (data.color == color) {
            matching_ranks.emplace_back(data.key, data.rank);
        }
    }

    // Sort by key to determine rank order within subgroup
    std::sort(matching_ranks.begin(), matching_ranks.end());

    // Extract just the ranks for splitGroup
    std::vector<int> subgroup_ranks;
    subgroup_ranks.reserve(matching_ranks.size());
    for (const auto& [k, r] : matching_ranks) {
        subgroup_ranks.push_back(r);
    }

    // Use requires-constrained helper to call splitGroup
    auto new_pg = CallSplitGroup(pg_, subgroup_ranks);

    auto child = std::make_unique<ProcessGroupFrontendComm>(std::move(new_pg));
    child->owns_split_group_ = true;
    return child;
}

}  // namespace yccl
