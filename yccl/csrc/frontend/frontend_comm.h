#pragma once

#include <cstddef>
#include <memory>
#include <type_traits>
#include <vector>

namespace yccl {

// Abstract interface for frontend communication operations
// Used during YCCL initialization to exchange metadata and setup InfiniBand connections
class IFrontendComm {
public:
    virtual ~IFrontendComm() = default;

    // Get rank within this communicator
    virtual int GetRank() const = 0;

    // Get size of this communicator
    virtual int GetSize() const = 0;

    // Allgather operation: gather data from all ranks
    // Each rank provides send_count bytes, receives recv_count * size bytes
    virtual void Allgather(
        const void* send_buf,
        size_t send_count,
        void* recv_buf,
        size_t recv_count
    ) = 0;

    template<typename T>
    std::vector<T> AllgatherValue(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        std::vector<T> peers(GetSize());
        Allgather(&value, sizeof(T), peers.data(), sizeof(T));
        return peers;
    }

    // Alltoall operation: personalized all-to-all exchange
    // Each rank sends send_count bytes to each other rank
    // Each rank receives recv_count bytes from each other rank
    virtual void Alltoall(
        const void* send_buf,
        size_t send_count,
        void* recv_buf,
        size_t recv_count
    ) = 0;

    virtual void Barrier() = 0;

    // Split communicator into subgroups
    // Ranks with same color go into same subgroup
    // Within subgroup, ranks are ordered by key
    virtual std::unique_ptr<IFrontendComm> Split(int color, int key) = 0;
};

}  // namespace yccl
