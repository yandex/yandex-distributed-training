#pragma once

#include "frontend_comm.h"
#include <mpi.h>

namespace yccl {

class MPIFrontendComm : public IFrontendComm {
public:
    // Create from existing MPI communicator
    // If owns_comm is true, will call MPI_Comm_free in destructor
    explicit MPIFrontendComm(MPI_Comm comm, bool owns_comm = false);

    ~MPIFrontendComm() override;

    // Disable copy, allow move
    MPIFrontendComm(const MPIFrontendComm&) = delete;
    MPIFrontendComm& operator=(const MPIFrontendComm&) = delete;
    MPIFrontendComm(MPIFrontendComm&&) noexcept;
    MPIFrontendComm& operator=(MPIFrontendComm&&) noexcept;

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
    MPI_Comm comm_;
    bool owns_comm_;
    int rank_;
    int size_;
};

}  // namespace yccl
