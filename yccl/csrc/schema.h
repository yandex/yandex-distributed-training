#pragma once

#include <cstddef>
#include <vector>
#include <optional>

namespace yccl {

struct SchemaSend {
    size_t src_offset;
    size_t num_bytes;
    size_t dst_rank;
    size_t dst_offset;

    SchemaSend(size_t src_offset, size_t num_bytes, size_t dst_rank, size_t dst_offset);
};

struct Schema {
    std::vector<SchemaSend> sends;
    std::vector<size_t> recv_ranks;
    std::optional<SchemaSend> self_send;

    Schema(std::vector<SchemaSend> sends, std::vector<size_t> recv_ranks);

    // Sorting in (futile?) attempt to prevent thundering
    void Sort(size_t self_rank);
};

}  // namespace yccl
