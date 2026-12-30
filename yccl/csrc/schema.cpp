#include "schema.h"

#include <algorithm>
#include <c10/util/Exception.h>

namespace yccl {
SchemaSend::SchemaSend(size_t src_offset, size_t num_bytes, size_t dst_rank, size_t dst_offset)
    : src_offset(src_offset),
      num_bytes(num_bytes),
      dst_rank(dst_rank),
      dst_offset(dst_offset)
{
}

Schema::Schema(std::vector<SchemaSend> sends, std::vector<size_t> recv_ranks)
    : sends(std::move(sends)),
      recv_ranks(std::move(recv_ranks))
{
}


void Schema::Sort(size_t self_rank) {
    {
        const auto self_send_predicate = [self_rank] (const SchemaSend& send) { return send.dst_rank == self_rank; };
        auto sit = std::find_if(sends.begin(), sends.end(), self_send_predicate);
        if (sit != sends.end()) {
            self_send = *sit;
            sends.erase(sit);
            auto rit = std::find(recv_ranks.begin(), recv_ranks.end(), self_rank);
            TORCH_CHECK(rit != recv_ranks.end(), "Found self rank in sends but not in recvs", self_rank);
            recv_ranks.erase(rit);
        }

        TORCH_CHECK(std::find_if(sends.begin(), sends.end(), self_send_predicate) == sends.end(), "Only one self-send is allowed", self_rank);
        TORCH_CHECK(std::find(recv_ranks.begin(), recv_ranks.end(), self_rank) == recv_ranks.end(), "Only one self-send is allowed", self_rank);
    }

    const auto rank_comparator = [self_rank](size_t lhs, size_t rhs) {
        if (lhs >= self_rank && rhs < self_rank) {
            return true;
        }
        if (rhs >= self_rank && lhs < self_rank) {
            return false;
        }
        return lhs < rhs;
    };

    std::sort(sends.begin(), sends.end(), [&rank_comparator](const SchemaSend& lhs, const SchemaSend& rhs) {
        return rank_comparator(lhs.dst_rank, rhs.dst_rank);
    });
    std::sort(recv_ranks.begin(), recv_ranks.end(), [&rank_comparator](size_t lhs, size_t rhs) {
        return rank_comparator(rhs, lhs);
    });
}

}  // namespace yccl
