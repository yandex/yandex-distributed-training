#pragma once

#include "allocator.h"
#include "buffer_descriptor.h"
#include "host_func_launcher.h"
#include "ib_context.h"
#include "inter_all_to_all.h"
#include "schema.h"
#include "frontend/frontend_comm.h"

#include <c10/util/intrusive_ptr.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <memory>
#include <mpi.h>
#include <mutex>
#include <optional>
#include <pybind11/pybind11.h>
#include <torch/torch.h>
#include <unordered_map>

namespace yccl {

class InterAllToAll;
class LightHandle;

enum class HostFuncLauncherType {
    kVanilla,
    kThreadBased
};

struct RuntimeSettings {
    int64_t all_gather_receive_stages = 1;
    std::optional<int64_t> all_gather_send_stages;
    bool enable_raw_profiling = false;
    bool use_low_contention_reduce_scatter = false;
    HostFuncLauncherType host_func_launcher = HostFuncLauncherType::kVanilla;

    int64_t AllGatherSendStages() const {
        return all_gather_send_stages.value_or(all_gather_receive_stages);
    }
};

class LightHandle {
public:
    // For each rank in the global group (i.e., MPI_COMM_WORLD), the YCCL handle establishes two sub-groups:
    //   1. The inter-group that is used to copy data over InfiniBand (typically between hosts, but not necessarily).
    //   2. The intra-group that is used to copy data over NVLink within a single host.
    //
    // YCCL collectives work roughly as follows (the details vary between the collectives, but the general idea is the same):
    //   1. Ranks within the groups are assigned sequentially, sorted by the original rank in MPI_COMM_WORLD.
    //   2. The size (i.e. number of GPUs) of each inter-group (intra-group) is `inter_size` (`intra_size`).
    //   3. The input/output tensors of the collectives are split into `inter_size * intra_size` equally sized chunks.
    //   4. A handle with rank `{inter,intra}_rank` is responsible for the chunk with index `inter_rank * intra_size + intra_rank`.
    //
    // Here are some examples to make this clearer.
    //
    // Example #1: pure data parallelism on 16 ranks (2 hosts with 8 GPUs each)
    //    * inter_color = original_rank % 8
    //    * intra_color = original_rank / 8
    // This means there are:
    //    * 2 intra-groups of size 8 each: ranks 0...7 and 8...15
    //    * 8 inter-groups of size 2 each: ranks 0+8, 1+9, 2+10, 3+11, 4+12, 5+13, 6+14, and 7+15
    //    * the collectives process tensors with 16 (2*8) chunks
    //    * original rank #5 (for example) belongs to intra-group 0...7 and inter-group 5+13
    //
    // Example #2: data parallelism + tensor parallelism of size 2 on 16 ranks (2 hosts with 8 GPUs each)
    //    * inter_color = original_rank % 8
    //    * intra_color = original_rank / 4
    // This means there are:
    //    * 4 intra-groups of size 4 each: ranks 0...3, 4...7, 8...11, and 12...15
    //    * 8 inter-groups of size 2 each: ranks 0+8, 1+9, 2+10, 3+11, 4+12, 5+13, 6+14, and 7+15
    //    * the collectives process tensors with 8 (2*4) chunks
    //    * original rank #5 (for example) belongs to intra-group 4...7 and inter-group 5+13
    //
    // Example #3: virtual hosts inside a single physical host with 8 GPUs (e.g., for testing)
    //    * inter_color = original_rank % 4
    //    * intra_color = original_rank / 4
    // This means there are:
    //    * 2 intra-groups of size 4 each: ranks 0...3 and 4...7
    //    * 4 inter-groups of size 2 each: ranks 0+4, 1+5, 2+6, 3+7
    //    * the collectives process tensors with 8 (2*4) chunks
    //    * original rank #5 (for example) belongs to intra-group 4...7 and inter-group 1+5
    // Receive stages group sources for fanout. Send stages limit in-flight peer sends
    // and default to the receive count.
    // pg: optional ProcessGroup pointer for frontend communication (if nullptr, uses MPI)
    LightHandle(
        int inter_color,
        int intra_color,
        std::shared_ptr<Allocator> allocator,
        std::optional<int64_t> all_gather_receive_stages,
        c10::intrusive_ptr<c10d::ProcessGroup> pg = nullptr,
        std::optional<int64_t> all_gather_send_stages = std::nullopt
    );
    ~LightHandle();
    LightHandle(const LightHandle&) = delete;
    LightHandle& operator=(const LightHandle&) = delete;
    LightHandle(LightHandle&&) = delete;
    LightHandle& operator=(LightHandle&&) = delete;

    int InterSize() const;
    int IntraSize() const;

    // Collective initialization call. It must be called by all ranks in the
    // same order. A shorter prefix with the same data pointer can later be
    // passed to a collective.
    void RegisterForOutput(torch::Tensor output_buffer);
    void AllGather(torch::Tensor input_buffer, torch::Tensor output_buffer);
    // The full byte ranges of io_buffer and intermediate_buffer must be disjoint.
    void ReduceScatter(torch::Tensor io_buffer, torch::Tensor intermediate_buffer);

    void EnableProfiling();
    void ProcessProfilingEvents();
    void ProcessProfilingEventsOnStream();

    // Update runtime settings (should be called during initialization or between training iterations)
    void UpdateRuntimeSettings(RuntimeSettings new_settings);
    // Get current runtime settings for inspection
    RuntimeSettings GetRuntimeSettings() const;

    void MuonAllToAll(torch::Tensor input_buffer, torch::Tensor output_buffer, Schema schema);

private:
    friend class Allocator;
    friend class InterAllToAll;
    friend void yccl::RunInterAllToAll(
        size_t, size_t, size_t, size_t,
        bool,
        size_t,
        LightHandle*, const MemoryRegion&, BufferDescriptor*, AllToAllType,
        std::function<void()>,
        std::function<void(size_t, size_t)>,
        cudaStream_t
    );
    friend void RunMuonAllToAll(
        LightHandle*,
        const MemoryRegion&,
        BufferDescriptor*,
        Schema,
        cudaStream_t
    );

    struct IbPeerContext {
        uint32_t lid_{};
        ibv_mtu mtu_{};
        uint32_t qp_num_{};

        char ib_name_[16]{};
        int gpu_id_{};
        int numa_node_{};
    };

    struct OwnedQp {
        ibv_qp* qp_{};

        OwnedQp() = default;
        ~OwnedQp();
    };

    void AddProfilingEvents(const BufferInterProfilingData& timestamps);

    void MakeIbQps();
    void EstablishIbConnections();

    size_t ConvertNumelToBytes(size_t numel, torch::ScalarType dtype) const;
    // Returns the appropriate chunk size in bytes for the first `numel`
    // elements of the full buffer used in the collective.
    size_t GetChunkBytes(size_t numel, bool check_alignment, torch::ScalarType dtype) const;

    size_t CreateBufferDescriptor(MemoryRegion output);

    void ExchangeBuffersIntra(BufferDescriptor& buf_desc);
    void ExchangeBuffersInter(BufferDescriptor& buf_desc);
    void AllocateInterAuxData(BufferDescriptor& buf_desc);
    BufferDescriptor& GetBufferDescriptor(torch::Tensor data_buffer);
    void PrepareSuspend();
    void FinishResume();

    // Guards the access to `profiling_*_` fields below.
    std::mutex profiling_mutex_;
    bool profiling_enabled_;
    std::vector<BufferInterProfilingData> profiling_events_;

    // Runtime settings
    RuntimeSettings runtime_settings_;
    std::unique_ptr<IHostFuncLauncher> vanilla_launcher_;
    std::unique_ptr<IHostFuncLauncher> thread_based_launcher_;
    bool rdma_flush_required_ = false;
    bool rdma_host_flush_supported_ = false;

    size_t max_sends_ = 1;

    int orig_rank_;

    // Frontend communication abstraction
    std::unique_ptr<IFrontendComm> frontend_comm_;
    std::unique_ptr<IFrontendComm> inter_comm_;
    std::unique_ptr<IFrontendComm> intra_comm_;

    int inter_rank_;
    int inter_size_;

    int intra_rank_;
    int intra_size_;

    std::shared_ptr<Allocator> allocator_;
    const IbContext* ib_ctx_;
    ibv_cq* cq_{};

    // One queue/peer context per member of the inter-group (including a dummy one for ourselves).
    std::vector<OwnedQp> qps_;
    std::vector<IbPeerContext> peer_ib_ctxs_;

    // Using deque, so pointers in running all-to-all operations will not become invalidated
    // on concurrent Add<some>Buffer(...) call
    std::deque<BufferDescriptor> buffer_descs_;
    std::unordered_map<uintptr_t, size_t> data_to_buf_desc_;

    // Cached pointer to the active host function launcher for hot path performance
    IHostFuncLauncher* host_func_launcher_;
};


}
