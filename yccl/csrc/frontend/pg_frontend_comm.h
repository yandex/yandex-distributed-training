#pragma once

#include "frontend_comm.h"
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <c10/util/intrusive_ptr.h>
#include <torch/torch.h>
#include <memory>

namespace yccl {

class ProcessGroupFrontendComm : public IFrontendComm {
public:
    // The caller is responsible for shutting down the supplied ProcessGroup.
    explicit ProcessGroupFrontendComm(c10::intrusive_ptr<c10d::ProcessGroup> pg);

    ~ProcessGroupFrontendComm() override;
    ProcessGroupFrontendComm(const ProcessGroupFrontendComm&) = delete;
    ProcessGroupFrontendComm& operator=(const ProcessGroupFrontendComm&) = delete;
    ProcessGroupFrontendComm(ProcessGroupFrontendComm&&) = delete;
    ProcessGroupFrontendComm& operator=(ProcessGroupFrontendComm&&) = delete;

    int GetRank() const override;
    int GetSize() const override;

    void Allgather(
        const void* send_buf,
        size_t send_count,
        void* recv_buf,
        size_t recv_count
    ) override;

    void Alltoall(
        const void* send_buf,
        size_t send_count,
        void* recv_buf,
        size_t recv_count
    ) override;

    void Barrier() override;

    std::unique_ptr<IFrontendComm> Split(int color, int key) override;

private:
    c10::intrusive_ptr<c10d::ProcessGroup> pg_;
    bool owns_split_group_ = false;
    int rank_;  // Rank within this group
    int size_;  // Size of this group
    torch::Device device_;  // GPU device for communication

    // Helper to create GPU tensor and copy from CPU buffer
    torch::Tensor CreateGpuTensorFromCpu(const void* cpu_data, size_t count);

    // Helper to copy GPU tensor back to CPU buffer
    void CopyGpuTensorToCpu(const torch::Tensor& gpu_tensor, void* cpu_data, size_t count);
};

}  // namespace yccl
