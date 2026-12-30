#include "inter_all_to_all.h"

#include "safe_wrappers.h"
#include "yccl.h"

#include <ATen/ceil_div.h>
#include <c10/util/Exception.h>
#include <c10/util/ScopeExit.h>

#include <algorithm>
#include <cstring>
#include <span>
#include <variant>

namespace yccl {

namespace {
// Senders visit rank + 1, rank + 2, ... so incoming batches start at rank - 1.
class ReceiveStages {
public:
    ReceiveStages(size_t rank, size_t world_size, size_t num_stages, AllToAllType type)
        : rank_(rank)
        , world_size_(world_size)
    {
        TORCH_CHECK(num_stages >= 1 && num_stages <= world_size, "Stage count must be between 1 and inter_size");
        basic_size_ = 1 + (world_size - 1) / num_stages;
        // AllGather's local row is ready before any remote payload arrives.
        first_size_ = type == AllToAllType::kAllGather ? 1 : basic_size_;
        count_ = 1 + at::ceil_div(world_size_ - first_size_, basic_size_);
    }

    size_t Count() const {
        return count_;
    }
    size_t BasicSize() const {
        return basic_size_;
    }
    size_t Size(size_t stage) const {
        return stage == 0 ? first_size_ : std::min(basic_size_, world_size_ - StageBegin(stage));
    }
    size_t StageForPeer(size_t peer) const {
        const size_t distance = (rank_ + world_size_ - peer) % world_size_;
        return distance < first_size_ ? 0 : 1 + (distance - first_size_) / basic_size_;
    }

    template <typename Callback>
    void ForEachRange(size_t stage, Callback&& callback) const {
        const size_t end = (rank_ + world_size_ - StageBegin(stage) + 1) % world_size_;
        const size_t begin = (end + world_size_ - Size(stage)) % world_size_;
        if (begin == end) {
            callback(0, world_size_);
        } else if (begin < end) {
            callback(begin, end);
        } else {
            callback(begin, world_size_);
            if (end != 0) {
                callback(0, end);
            }
        }
    }

private:
    size_t StageBegin(size_t stage) const {
        return stage == 0 ? 0 : first_size_ + (stage - 1) * basic_size_;
    }

    size_t rank_;
    size_t world_size_;
    size_t basic_size_;
    size_t first_size_;
    size_t count_;
};

struct StridedTransfers {
    size_t bytes;
    size_t input_offset;
    size_t input_stride;
    size_t output_offset;
};

// Describes the data movement, independently of the RDMA progress protocol.
// Regular collectives compute their peers/offsets directly without allocating
// a schema. Sparse exchanges own a sorted copy of the user's schema.
class TransferPlan {
public:
    static constexpr size_t kMuonWriteBytes = size_t{1} << 30;

    using Transfers = std::variant<StridedTransfers, Schema>;

    TransferPlan(size_t rank, size_t world_size, Transfers transfers)
        : rank_(rank)
        , world_size_(world_size)
        , transfers_(std::move(transfers))
    {
    }

    size_t SendCount() const {
        return GetSchema() ? GetSchema()->sends.size() : world_size_ - 1;
    }
    size_t RecvCount() const {
        return GetSchema() ? GetSchema()->recv_ranks.size() : world_size_ - 1;
    }
    size_t SendPeer(size_t index) const {
        return GetSchema() ? GetSchema()->sends[index].dst_rank : (rank_ + index + 1) % world_size_;
    }

    SchemaSend Send(size_t index) const {
        return GetSchema() ? GetSchema()->sends[index] : SendTo(SendPeer(index));
    }

    size_t RecvPeer(size_t index) const {
        return GetSchema() ? GetSchema()->recv_ranks[index] : (rank_ + world_size_ - index - 1) % world_size_;
    }

    std::optional<SchemaSend> SelfSend() const {
        return GetSchema() ? GetSchema()->self_send : std::optional<SchemaSend>(SendTo(rank_));
    }

    // Zero denotes a schema with no uniform chunk size in profiling metadata.
    size_t ProfilingChunkBytes() const {
        const auto* strided = std::get_if<StridedTransfers>(&transfers_);
        return strided ? strided->bytes : 0;
    }

    // Preserve regular collectives' single-write behavior, including empty
    // chunks. Muon splits large transfers and uses only a notification for an
    // empty send. Both use the same posting and completion accounting below.
    size_t WriteCount(const SchemaSend& send) const {
        return GetSchema() ? send.num_bytes / kMuonWriteBytes + (send.num_bytes % kMuonWriteBytes != 0) : 1;
    }

    size_t WriteOffset(size_t index) const {
        return GetSchema() ? index * kMuonWriteBytes : 0;
    }
    size_t WriteBytes(const SchemaSend& send, size_t index) const {
        return GetSchema() ? std::min(kMuonWriteBytes, send.num_bytes - WriteOffset(index)) : send.num_bytes;
    }

private:
    const Schema* GetSchema() const {
        return std::get_if<Schema>(&transfers_);
    }

    SchemaSend SendTo(size_t peer) const {
        const auto& strided = std::get<StridedTransfers>(transfers_);
        return {strided.input_offset + peer * strided.input_stride, strided.bytes, peer, strided.output_offset};
    }

    size_t rank_;
    size_t world_size_;
    Transfers transfers_;
};

enum class WrType : uint32_t {
    kUnknown = 0,
    kRecv = 1u << 0,
    kSignalPeer = 1u << 1,
    kSend = 1u << 2,
    kSendImm = 1u << 3,
};

constexpr uint32_t operator|(WrType lhs, WrType rhs) {
    return static_cast<uint32_t>(lhs) | static_cast<uint32_t>(rhs);
}

constexpr uint32_t operator|(uint32_t lhs, WrType rhs) {
    return lhs | static_cast<uint32_t>(rhs);
}

// Every peer owns max_sends consecutive data-write IDs. Encode/decode in one
// place so split writes cannot be mistaken for different peers when profiling.
class WrRanges {
public:
    WrRanges(uint64_t sequence, size_t world_size, size_t max_sends)
        : world_size_(world_size)
        , max_sends_(max_sends)
    {
        begin_ = sequence * (3 + max_sends) * world_size;
    }

    uint64_t Begin(WrType type) const {
        switch (type) {
            case WrType::kRecv: return begin_;
            case WrType::kSignalPeer: return begin_ + world_size_;
            case WrType::kSend: return begin_ + 2 * world_size_;
            case WrType::kSendImm: return begin_ + (2 + max_sends_) * world_size_;
            default: TORCH_CHECK(false, "Unknown work request type");
        }
    }

    uint64_t Id(WrType type, size_t peer, size_t part = 0) const {
        return Begin(type) + (type == WrType::kSend ? peer * max_sends_ + part : peer);
    }

    WrType Type(uint64_t id) const {
        if (id < begin_) return WrType::kUnknown;
        if (id < Begin(WrType::kSignalPeer)) return WrType::kRecv;
        if (id < Begin(WrType::kSend)) return WrType::kSignalPeer;
        if (id < Begin(WrType::kSendImm)) return WrType::kSend;
        if (id < Begin(WrType::kSendImm) + world_size_) return WrType::kSendImm;
        return WrType::kUnknown;
    }

    size_t Peer(uint64_t id, WrType type) const {
        const auto offset = id - Begin(type);
        return type == WrType::kSend ? offset / max_sends_ : offset;
    }

private:
    size_t world_size_;
    size_t max_sends_;
    uint64_t begin_;
};


volatile uint64_t* AsVolatileUint64(const CpuIbBuffer& buffer) {
    return static_cast<volatile uint64_t*>(buffer.GetBuffer().Data());
}

struct NumCompletions {
    size_t recv = 0;
    size_t signal_peer = 0;
    size_t send = 0;
    size_t send_imm = 0;
};

// Trace bookkeeping only; transfer decisions must not depend on these fields.
class InterAllToAllProfiling {
    using Clock = std::chrono::system_clock;
public:
    InterAllToAllProfiling(BufferInterProfilingData& data, AllToAllType type)
        : data_(data)
        , type_(type)
    {}

    void Begin(uint64_t sequence, const TransferPlan& plan, const MemoryRegion& input,
               const BufferDescriptor& buffer, size_t rank, size_t world_size) {
        data_.all_to_all_type_ = type_;
        data_.chunk_bytes_ = plan.ProfilingChunkBytes();
        data_.inter_size_ = world_size;
        data_.input_addr_ = reinterpret_cast<uint64_t>(input.Data());
        data_.output_addr_ = reinterpret_cast<uint64_t>(buffer.registered_output_.Data());
        data_.iteration_ = sequence;
        data_.all_to_all_.first = Clock::now();
        data_.all_to_all_wait_.first = Clock::now();
        data_.last_peer_to_wait_ = rank;
        if (plan.SelfSend()) {
            // Kineto requires a nonzero duration for the completed local copy.
            using namespace std::chrono_literals;
            data_.recv_[rank] = data_.signal_peer_[rank] = data_.send_[rank] =
                {data_.all_to_all_.first, data_.all_to_all_.first + 1ns};
            data_.recv_iteration_[rank] = data_.send_iteration_[rank] = sequence;
        }
    }

    void RecordPosted(WrType type, size_t peer) {
        Span(type, peer).first = Clock::now();
        if (type == WrType::kRecv) data_.recv_iteration_[peer] = data_.iteration_;
        if (type == WrType::kSend) data_.send_iteration_[peer] = data_.iteration_;
    }

    void RecordCompleted(WrType type, size_t peer) {
        Span(type, peer).second = Clock::now();
    }
    void RecordReadyPeer(size_t peer) {
        data_.last_peer_to_wait_ = peer;
    }

    void EndWait() {
        data_.all_to_all_wait_.second = Clock::now();
        data_.all_to_all_send_.first = Clock::now();
    }

    const BufferInterProfilingData& Finish() {
        data_.all_to_all_send_.second = Clock::now();
        data_.all_to_all_.second = Clock::now();
        return data_;
    }

private:
    TimeSpan& Span(WrType type, size_t peer) {
        switch (type) {
            case WrType::kRecv: return data_.recv_[peer];
            case WrType::kSignalPeer: return data_.signal_peer_[peer];
            case WrType::kSend:
            case WrType::kSendImm: return data_.send_[peer];
            default: TORCH_CHECK(false, "Unknown profiling request type");
        }
    }

    BufferInterProfilingData& data_;
    AllToAllType type_;
};

constexpr uint32_t kHandshakeCompletions = WrType::kRecv | WrType::kSignalPeer;
constexpr uint32_t kTransferCompletions = WrType::kRecv | WrType::kSend | WrType::kSendImm;
}  // namespace

// One protocol for regular and sparse exchanges:
//   1. Post receives and advertise readiness to incoming peers.
//   2. Wait for outgoing peers' readiness and drain our readiness-write completions.
//   3. Send payloads followed by one IBV_WR_RDMA_WRITE_WITH_IMM per peer
//      to notify the receiver that its payload is ready.
//   4. Drain all receive, payload and notification completions.
//
// Stages depend only on receives, in reverse ring order. Out-of-order receives
// are counted immediately, but callbacks are released in stage order. Limit
// outstanding peer sends independently to retain inter/intra overlap.
// Sends do not depend on receives, so this limit cannot introduce a dependency
// cycle between peers. The final stage drains sends as well as receives.
class InterAllToAll {
public:
    InterAllToAll(LightHandle& handle, const MemoryRegion& input, BufferDescriptor& buffer,
                  TransferPlan plan, size_t num_stages, AllToAllType type)
        : handle_(handle)
        , input_(input)
        , buffer_(buffer)
        , plan_(std::move(plan))
        , stages_(handle.inter_rank_, handle.inter_size_, num_stages, type)
        , send_window_(type == AllToAllType::kAllGather
              ? at::ceil_div<size_t>(handle.inter_size_, handle.runtime_settings_.AllGatherSendStages())
              : stages_.BasicSize())
        , profiling_(buffer.aux_data_.profiling_data_, type)
        , stage_recvs_(stages_.Count(), 0)
    {}

    static void Launch(InterAllToAll* operation, cudaStream_t stream,
                       const std::function<void()>& on_stage_finished = {},
                       const std::function<void(size_t, size_t)>& on_chunks_ready = {},
                       bool copy_self = true) {
        if (const auto self = operation->plan_.SelfSend(); self && copy_self) {
            const auto* src = static_cast<const uint8_t*>(operation->input_.Data()) + self->src_offset;
            auto* dst = static_cast<uint8_t*>(operation->buffer_.registered_output_.Data()) + self->dst_offset;
            if (src != dst) {
                CUDA_OR_DIE(cudaMemcpyAsync(dst, src, self->num_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }

        // Callbacks own the operation and may delete it as soon as they run.
        const auto stages = operation->stages_;
        auto* launcher = operation->handle_.host_func_launcher_;
        for (size_t stage = 0; stage < stages.Count(); ++stage) {
            launcher->launch(stream, RunStage, operation);
            if (on_stage_finished) {
                on_stage_finished();
            }
            if (on_chunks_ready) {
                stages.ForEachRange(stage, on_chunks_ready);
            }
        }
    }

private:
    static void RunStage(void* data) {
        auto* operation = static_cast<InterAllToAll*>(data);
        auto finish_stage = c10::make_scope_exit([operation] {
            if (++operation->stage_ == operation->stages_.Count()) {
                delete operation;
            }
        });
        operation->Progress();
    }

    bool CanFinishStageEarly() const {
        return stage_ + 1 < stages_.Count() && stage_recvs_[stage_] == stages_.Size(stage_);
    }

    void OnRecv(size_t peer) {
        ++stage_recvs_[stages_.StageForPeer(peer)];
    }

    void Poll(const WrRanges& ids, uint32_t expected_types) {
        auto& aux = buffer_.aux_data_;
        const int count = ibv_poll_cq(handle_.cq_, aux.completions_.size(), aux.completions_.data());
        TORCH_CHECK(count >= 0, "Failed to poll the completion queue: ", strerror(errno));
        for (const auto& completion : std::span(aux.completions_.data(), static_cast<size_t>(count))) {
            const auto type = ids.Type(completion.wr_id);
            TORCH_CHECK(completion.status == IBV_WC_SUCCESS,
                        "Completion for wr_id ", completion.wr_id, " failed with status ", ibv_wc_status_str(completion.status),
                        " rank: ", handle_.inter_rank_, " type: ", static_cast<uint32_t>(type));
            TORCH_CHECK((expected_types & static_cast<uint32_t>(type)) != 0,
                        "Unexpected WR type: ", static_cast<uint32_t>(type), " for wr_id: ", completion.wr_id);
            const size_t peer = ids.Peer(completion.wr_id, type);
            switch (type) {
                case WrType::kRecv:
                    // Immediate data carries the low 32 bits of the 64-bit
                    // readiness sequence, as required by the verbs interface.
                    TORCH_CHECK(completion.imm_data == static_cast<uint32_t>(sequence_),
                                "Unexpected receive sequence: ", completion.imm_data, " expected: ", static_cast<uint32_t>(sequence_));
                    ++completed_.recv;
                    OnRecv(peer);
                    break;
                case WrType::kSignalPeer:
                    ++completed_.signal_peer;
                    break;
                case WrType::kSend:
                    ++completed_.send;
                    break;
                case WrType::kSendImm:
                    ++completed_.send_imm;
                    break;
                default:
                    TORCH_CHECK(false, "Unknown work request type");
            }
            profiling_.RecordCompleted(type, peer);
        }
    }

    void Start() {
        auto* local_sequence = AsVolatileUint64(*buffer_.inter_seq_num_local_);
        sequence_ = *local_sequence + 1;
        *local_sequence = sequence_;
        if (plan_.SelfSend()) {
            OnRecv(handle_.inter_rank_);
        }
        profiling_.Begin(sequence_, plan_, input_, buffer_, handle_.inter_rank_, handle_.inter_size_);
    }

    void PostReceives(const WrRanges& ids) {
        const auto& local = buffer_.inter_seq_num_local_->Mr();
        ibv_sge sequence_sg{};
        sequence_sg.addr = reinterpret_cast<uint64_t>(local.addr);
        sequence_sg.length = sizeof(uint64_t);
        sequence_sg.lkey = local.lkey;

        ibv_recv_wr recv{};
        ibv_recv_wr* bad_recv{};
        ibv_send_wr signal{};
        ibv_send_wr* bad_signal{};
        signal.sg_list = &sequence_sg;
        signal.num_sge = 1;
        signal.opcode = IBV_WR_RDMA_WRITE;
        signal.send_flags = IBV_SEND_SIGNALED;

        for (size_t index = 0; index < plan_.RecvCount(); ++index) {
            const size_t peer = plan_.RecvPeer(index);
            recv.wr_id = ids.Id(WrType::kRecv, peer);
            profiling_.RecordPosted(WrType::kRecv, peer);
            const int recv_error = ibv_post_recv(handle_.qps_[peer].qp_, &recv, &bad_recv);
            TORCH_CHECK(recv_error == 0, "Failed to post receive from ", peer, ": ", strerror(recv_error));

            signal.wr_id = ids.Id(WrType::kSignalPeer, peer);
            signal.wr.rdma.remote_addr = buffer_.inter_peer_seq_nums_[peer].addr;
            signal.wr.rdma.rkey = buffer_.inter_peer_seq_nums_[peer].rkey;
            profiling_.RecordPosted(WrType::kSignalPeer, peer);
            const int signal_error = ibv_post_send(handle_.qps_[peer].qp_, &signal, &bad_signal);
            TORCH_CHECK(signal_error == 0, "Failed to signal readiness to ", peer, ": ", strerror(signal_error));
        }
    }

    void WaitForPeers(const WrRanges& ids) {
        auto& aux = buffer_.aux_data_;
        std::fill(aux.sent_to_peer_.begin(), aux.sent_to_peer_.end(), false);
        const auto* received_sequences = AsVolatileUint64(*buffer_.inter_seq_num_recv_);
        size_t ready = 0;
        while (ready < plan_.SendCount() || completed_.signal_peer < plan_.RecvCount()) {
            for (size_t index = 0; index < plan_.SendCount(); ++index) {
                const size_t peer = plan_.SendPeer(index);
                if (!aux.sent_to_peer_[peer] && received_sequences[peer] == sequence_) {
                    aux.sent_to_peer_[peer] = true;
                    ++ready;
                    profiling_.RecordReadyPeer(peer);
                }
            }
            Poll(ids, kHandshakeCompletions);
        }
        profiling_.EndWait();
    }

    void PostSend(const WrRanges& ids, const SchemaSend& send) {
        const size_t peer = send.dst_rank;
        profiling_.RecordPosted(WrType::kSend, peer);

        ibv_sge data{};
        data.lkey = input_.Mr().lkey;
        ibv_send_wr write{};
        ibv_send_wr* bad_write{};
        write.sg_list = &data;
        write.num_sge = 1;
        write.opcode = IBV_WR_RDMA_WRITE;
        write.send_flags = IBV_SEND_SIGNALED;
        write.wr.rdma.rkey = buffer_.inter_peer_outputs_[peer].rkey;
        TORCH_CHECK(plan_.WriteCount(send) <= handle_.max_sends_,
                    "Transfer exceeds YCCL_EXPERIMENTAL_MAX_SENDS");
        for (size_t part = 0; part < plan_.WriteCount(send); ++part) {
            const size_t offset = plan_.WriteOffset(part);
            data.addr = reinterpret_cast<uint64_t>(input_.Data()) + send.src_offset + offset;
            data.length = plan_.WriteBytes(send, part);
            write.wr_id = ids.Id(WrType::kSend, peer, part);
            write.wr.rdma.remote_addr = buffer_.inter_peer_outputs_[peer].addr + send.dst_offset + offset;
            const int error = ibv_post_send(handle_.qps_[peer].qp_, &write, &bad_write);
            TORCH_CHECK(error == 0, "Failed to send data to ", peer, " (part ", part, "): ", strerror(error));
            ++writes_posted_;
        }

        ibv_send_wr notification{};
        ibv_send_wr* bad_notification{};
        notification.wr_id = ids.Id(WrType::kSendImm, peer);
        notification.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        notification.send_flags = IBV_SEND_SIGNALED;
        notification.imm_data = static_cast<uint32_t>(sequence_);
        const int error = ibv_post_send(handle_.qps_[peer].qp_, &notification, &bad_notification);
        TORCH_CHECK(error == 0, "Failed to notify ", peer, ": ", strerror(error));
    }

    void Progress() {
        if (stage_ == 0) {
            Start();
        }
        const WrRanges ids(sequence_, handle_.inter_size_, handle_.max_sends_);
        if (stage_ == 0) {
            PostReceives(ids);
            WaitForPeers(ids);
        }
        if (CanFinishStageEarly()) {
            return;
        }

        for (; next_send_ < plan_.SendCount(); ++next_send_) {
            while (next_send_ >= completed_.send_imm + send_window_) {
                Poll(ids, kTransferCompletions);
                if (CanFinishStageEarly()) {
                    return;
                }
            }
            PostSend(ids, plan_.Send(next_send_));
        }
        while (completed_.recv < plan_.RecvCount() || completed_.send < writes_posted_ || completed_.send_imm < plan_.SendCount()) {
            Poll(ids, kTransferCompletions);
            if (CanFinishStageEarly()) {
                return;
            }
        }
        if (stage_ + 1 == stages_.Count()) {
            handle_.AddProfilingEvents(profiling_.Finish());
        }
    }

    LightHandle& handle_;
    MemoryRegion input_;
    BufferDescriptor& buffer_;
    TransferPlan plan_;
    ReceiveStages stages_;
    const size_t send_window_;
    InterAllToAllProfiling profiling_;
    std::vector<size_t> stage_recvs_;
    size_t stage_ = 0;
    size_t next_send_ = 0;
    size_t writes_posted_ = 0;
    uint64_t sequence_ = 0;
    NumCompletions completed_;
};

void RunInterAllToAll(
    size_t chunk_bytes, size_t input_buffer_offset,
    size_t input_buffer_stride, size_t output_chunk_stride,
    bool use_full_rank_for_output,
    size_t num_stages_hint,
    LightHandle* handle, const MemoryRegion& input_buffer, BufferDescriptor* buf_desc, AllToAllType type,
    std::function<void()> on_stage_finished,
    std::function<void(size_t, size_t)> on_chunks_ready,
    cudaStream_t stream
) {
    const size_t output_rank = use_full_rank_for_output
        ? handle->inter_rank_ * handle->intra_size_ + handle->intra_rank_
        : handle->inter_rank_;
    TransferPlan plan(handle->inter_rank_, handle->inter_size_, StridedTransfers{
        chunk_bytes, input_buffer_offset, input_buffer_stride, output_rank * output_chunk_stride
    });
    InterAllToAll::Launch(new InterAllToAll(
        *handle, input_buffer, *buf_desc, std::move(plan),
        num_stages_hint, type
    ), stream, on_stage_finished, on_chunks_ready,
        /*copy_self=*/type != AllToAllType::kReduceScatter);
}

void RunMuonAllToAll(LightHandle* handle, const MemoryRegion& input_buffer, BufferDescriptor* buf_desc, Schema schema, cudaStream_t stream) {
    TransferPlan plan(handle->inter_rank_, handle->inter_size_, std::move(schema));
    InterAllToAll::Launch(new InterAllToAll(
        *handle, input_buffer, *buf_desc, std::move(plan),
        1, AllToAllType::kMuon
    ), stream);
}

}  // namespace yccl
