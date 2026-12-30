#include "mpi_frontend_comm.h"
#include "../safe_wrappers.h"
#include <c10/util/Exception.h>
#include <c10/util/Logging.h>

namespace yccl {

MPIFrontendComm::MPIFrontendComm(MPI_Comm comm, bool owns_comm)
    : comm_(comm)
    , owns_comm_(owns_comm)
    , rank_(0)
    , size_(0)
{
    MPI_OR_DIE(MPI_Comm_rank(comm_, &rank_));
    MPI_OR_DIE(MPI_Comm_size(comm_, &size_));
}

MPIFrontendComm::~MPIFrontendComm() {
    if (owns_comm_ && comm_ != MPI_COMM_NULL) {
        // Don't throw exceptions in destructor - use LOG(ERROR) instead
        int result = MPI_Comm_free(&comm_);
        if (result != MPI_SUCCESS) {
            LOG(ERROR) << "Failed to free MPI communicator: error code " << result;
        }
    }
}

MPIFrontendComm::MPIFrontendComm(MPIFrontendComm&& other) noexcept
    : comm_(other.comm_)
    , owns_comm_(other.owns_comm_)
    , rank_(other.rank_)
    , size_(other.size_)
{
    other.comm_ = MPI_COMM_NULL;
    other.owns_comm_ = false;
}

MPIFrontendComm& MPIFrontendComm::operator=(MPIFrontendComm&& other) noexcept {
    if (this != &other) {
        if (owns_comm_ && comm_ != MPI_COMM_NULL) {
            int result = MPI_Comm_free(&comm_);
            if (result != MPI_SUCCESS) {
                LOG(ERROR) << "Failed to free MPI communicator in move assignment: error code " << result;
            }
        }
        comm_ = other.comm_;
        owns_comm_ = other.owns_comm_;
        rank_ = other.rank_;
        size_ = other.size_;
        other.comm_ = MPI_COMM_NULL;
        other.owns_comm_ = false;
    }
    return *this;
}

int MPIFrontendComm::GetRank() const {
    return rank_;
}

int MPIFrontendComm::GetSize() const {
    return size_;
}

void MPIFrontendComm::Allgather(
    const void* send_buf,
    size_t send_count,
    void* recv_buf,
    size_t recv_count
) {
    TORCH_CHECK(
        send_count == recv_count,
        "MPIFrontendComm::Allgather requires send_count == recv_count, got ",
        send_count, " and ", recv_count
    );

    MPI_OR_DIE(MPI_Allgather(
        send_buf, static_cast<int>(send_count), MPI_BYTE,
        recv_buf, static_cast<int>(recv_count), MPI_BYTE,
        comm_
    ));
}

void MPIFrontendComm::Alltoall(
    const void* send_buf,
    size_t send_count,
    void* recv_buf,
    size_t recv_count
) {
    TORCH_CHECK(
        send_count == recv_count,
        "MPIFrontendComm::Alltoall requires send_count == recv_count, got ",
        send_count, " and ", recv_count
    );

    MPI_OR_DIE(MPI_Alltoall(
        send_buf, static_cast<int>(send_count), MPI_BYTE,
        recv_buf, static_cast<int>(recv_count), MPI_BYTE,
        comm_
    ));
}

void MPIFrontendComm::Barrier() {
    MPI_OR_DIE(MPI_Barrier(comm_));
}

std::unique_ptr<IFrontendComm> MPIFrontendComm::Split(int color, int key) {
    MPI_Comm new_comm;
    MPI_OR_DIE(MPI_Comm_split(comm_, color, key, &new_comm));
    return std::make_unique<MPIFrontendComm>(new_comm, true);
}

}  // namespace yccl
