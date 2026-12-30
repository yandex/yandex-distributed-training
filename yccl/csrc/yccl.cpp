#include "yccl.h"

#include "ATen/record_function.h"
#include "buffer_descriptor.h"
#include "inter_all_to_all.h"
#include "intra_operations.cuh"
#include "kernel_helpers.h"
#include "reduce_postprocess.cuh"
#include "safe_wrappers.h"
#include "frontend/mpi_frontend_comm.h"
#include "frontend/pg_frontend_comm.h"

#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>

#include <algorithm>
#include <array>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <mpi.h>
#include <sstream>
#include <string>
#include <torch/csrc/profiler/orchestration/observer.h>
#include <torch/csrc/autograd/profiler_kineto.h>
#include <torch/extension.h>
#include <unistd.h>

#include <kineto/libkineto.h>
#include <kineto/time_since_epoch.h>

namespace {
    static constexpr uint32_t kMellanoxVendorId = 0x02c9;

    void DoProcessProfilingEvents(void* handle) {
        reinterpret_cast<yccl::LightHandle*>(handle)->ProcessProfilingEvents();
    }

    template <typename BufferType>
    uintptr_t AsUintptr(BufferType& buffer) {
        void* data = [&]() -> void* {
            if constexpr (requires { buffer.Data(); }) {
                return buffer.Data();
            } else if constexpr (requires { buffer.GetBuffer().Data(); }) {
                return buffer.GetBuffer().Data();
            } else {
                []<bool flag = false>() {
                    static_assert(
                        "BufferType must provide either Data() or Buffer().Data()"
                    );
                }();

                return 0;
            }
        }();

        return reinterpret_cast<uintptr_t>(data);
    }

    uint64_t* AsUint64(const yccl::GpuBuffer& buffer) {
        return static_cast<uint64_t*>(buffer.Data());
    }
}

namespace yccl {

LightHandle::LightHandle(
    int inter_color,
    int intra_color,
    std::shared_ptr<Allocator> allocator,
    std::optional<int64_t> all_gather_receive_stages,
    c10::intrusive_ptr<c10d::ProcessGroup> pg,
    std::optional<int64_t> all_gather_send_stages
)
    : profiling_enabled_(false)
    , allocator_(std::move(allocator))
{
    TORCH_CHECK(allocator_ != nullptr, "LightHandle requires an allocator");
    allocator_->CheckActive();
    c10::cuda::CUDAGuard device_guard(allocator_->Device());
    // Create frontend communicator (MPI or ProcessGroup)
    if (pg) {
        LOG(INFO) << "Using ProcessGroup frontend";
        frontend_comm_ = std::make_unique<ProcessGroupFrontendComm>(pg);
    } else {
        LOG(INFO) << "Using MPI frontend";
        frontend_comm_ = std::make_unique<MPIFrontendComm>(MPI_COMM_WORLD);
    }

    // Get global rank
    orig_rank_ = frontend_comm_->GetRank();

    // Create inter and intra subgroups
    inter_comm_ = frontend_comm_->Split(inter_color, orig_rank_);
    inter_rank_ = inter_comm_->GetRank();
    inter_size_ = inter_comm_->GetSize();
    TORCH_CHECK(inter_size_ > 0, "Expected at least one inter rank, got ", inter_size_);

    intra_comm_ = frontend_comm_->Split(intra_color, orig_rank_);
    intra_rank_ = intra_comm_->GetRank();
    intra_size_ = intra_comm_->GetSize();
    TORCH_CHECK(intra_size_ > 0, "Expected at least one intra rank, got ", intra_size_);
    TORCH_CHECK(
        static_cast<size_t>(intra_size_) <= kMaxIntraPeers,
        "Expected at most ", kMaxIntraPeers, " intra ranks, got ", intra_size_
    );
    TORCH_CHECK(
        (intra_size_ & (intra_size_ - 1)) == 0,
        "Expected the number of intra ranks to be a power of two, got ", intra_size_
    );

    LOG(INFO)
        << "orig=" << orig_rank_ << " -> "
        << "inter=" << inter_rank_ << "/" << inter_size_
        << ", intra=" << intra_rank_ << "/" << intra_size_;

    ib_ctx_ = &allocator_->IbCtx();

    {
        const char* max_sends_str = std::getenv("YCCL_EXPERIMENTAL_MAX_SENDS");
        if (max_sends_str != nullptr) {
            max_sends_ = std::stoull(max_sends_str);
        }
        TORCH_CHECK(max_sends_ > 0, "YCCL_EXPERIMENTAL_MAX_SENDS must be positive");
    }

    int rdma_writes_ordering = 0;
    CUDA_DRIVER_OR_DIE(cuDeviceGetAttribute(
        &rdma_writes_ordering, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING, allocator_->Device()
    ));
    rdma_flush_required_ = inter_size_ > 1 &&
        rdma_writes_ordering < CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER;
    if (rdma_flush_required_) {
        int flush_options = 0;
        CUDA_DRIVER_OR_DIE(cuDeviceGetAttribute(
            &flush_options, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS, allocator_->Device()
        ));
        rdma_host_flush_supported_ = (flush_options & CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST) != 0;
    }

    // Initialize both launcher types. The worker flushes before releasing the stream
    // when RDMA writes are not natively ordered for the owning GPU and host flush is supported.
    vanilla_launcher_ = MakeVanillaHostFuncLauncher();
    thread_based_launcher_ = MakeThreadBasedHostFuncLauncher(
        rdma_flush_required_ && rdma_host_flush_supported_
    );

    runtime_settings_.all_gather_receive_stages = all_gather_receive_stages.value_or(1);
    runtime_settings_.all_gather_send_stages = all_gather_send_stages;

    // Read environment variables to populate initial RuntimeSettings (for backward compatibility)
    {
        const char* enable_raw_profiling = std::getenv("YCCL_EXPERIMENTAL_ENABLE_RAW_PROFILING");
        runtime_settings_.enable_raw_profiling = (
            enable_raw_profiling != nullptr &&
            strcmp(enable_raw_profiling, "1") == 0
        );
    }

    {
        const char* use_low_contention_reduce_scatter = std::getenv(
            "YCCL_EXPERIMENTAL_USE_LOW_CONTENTION_REDUCE_SCATTER"
        );
        runtime_settings_.use_low_contention_reduce_scatter = (
            use_low_contention_reduce_scatter != nullptr &&
            strcmp(use_low_contention_reduce_scatter, "1") == 0
        );
    }

    {
        const char* use_thread_based = std::getenv("YCCL_EXPERIMENTAL_USE_THREAD_BASED_HOST_FUNC_LAUNCHER");
        if (use_thread_based != nullptr && strcmp(use_thread_based, "1") == 0) {
            runtime_settings_.host_func_launcher = HostFuncLauncherType::kThreadBased;
            LOG(INFO) << "Using thread-based host function launcher";
        } else {
            runtime_settings_.host_func_launcher = HostFuncLauncherType::kVanilla;
            LOG(INFO) << "Using vanilla host function launcher";
        }
    }

    UpdateRuntimeSettings(runtime_settings_);

    const size_t cq_capacity = std::max<size_t>(
        1,
        (3 + max_sends_) * static_cast<size_t>(inter_size_ - 1)
    );
    cq_ = ibv_create_cq(
        ib_ctx_->ctx_, cq_capacity, nullptr /*cq_context*/, nullptr /*channel*/, 0 /*comp_vector*/
    );
    TORCH_CHECK(cq_ != nullptr, "Failed to create a completion queue");
    MakeIbQps();
    EstablishIbConnections();

    allocator_->RegisterLightHandle(this);
}


LightHandle::~LightHandle() {
    allocator_->UnregisterLightHandle(this);
    // Avoid throwing exceptions in destructors.
    try {
        c10::cuda::CUDAGuard device_guard(allocator_->Device());
        for (auto& buffer_desc : buffer_descs_) {
            if (buffer_desc.intra_multicast_output_) {
                HandleDestructorException([&] {
                    CUDA_OR_DIE(cudaStreamSynchronize(buffer_desc.intra_copy_stream_));
                }, "draining the multicast copy stream");
                buffer_desc.intra_multicast_output_.reset();
            }
            HandleDestructorException([&] {
                if (buffer_desc.intra_copy_stream_) {
                    CUDA_OR_DIE(cudaStreamDestroy(buffer_desc.intra_copy_stream_));
                }
                if (buffer_desc.intra_copy_event_) {
                    CUDA_OR_DIE(cudaEventDestroy(buffer_desc.intra_copy_event_));
                }
            }, "releasing the intra copy stream and event");
        }
        qps_.clear();
        if (cq_ != nullptr) {
            IB_OR_DIE(ibv_destroy_cq(cq_));
            cq_ = nullptr;
        }
    } catch (const std::exception& ex) {
        LOG(ERROR) << "Exception when destroying a YCCL handle: " << ex.what();
    } catch (...) {
        LOG(ERROR) << "Unexpected exception when destroying a YCCL handle";
    }
}

void LightHandle::RegisterForOutput(torch::Tensor output_buffer) {
    c10::cuda::CUDAGuard device_guard(allocator_->Device());
    auto output = allocator_->Resolve(output_buffer);
    const uintptr_t ptr = reinterpret_cast<uintptr_t>(output.Data());
    TORCH_CHECK(
        data_to_buf_desc_.find(ptr) == data_to_buf_desc_.end(),
        "The output region at ", reinterpret_cast<void*>(ptr), " is already registered with this LightHandle"
    );
    const size_t id = CreateBufferDescriptor(std::move(output));
    data_to_buf_desc_.emplace(ptr, id);
}

void LightHandle::AllGather(torch::Tensor input_buffer, torch::Tensor output_buffer) {
    c10::cuda::CUDAGuard device_guard(allocator_->Device());
    TORCH_CHECK(
        input_buffer.dtype() == output_buffer.dtype(),
        "All gather input and output must have the same dtype"
    );
    auto input = allocator_->Resolve(input_buffer);
    auto& buf_desc = GetBufferDescriptor(output_buffer);
    const auto& output = buf_desc.registered_output_;
    const size_t chunk_bytes = input.size;
    const size_t world_size = static_cast<size_t>(inter_size_) * intra_size_;
    TORCH_CHECK(chunk_bytes <= output_buffer.nbytes() / world_size, "All-gather output is too small");
    if (&input.allocation == &output.allocation &&
        input.offset < output.offset + world_size * chunk_bytes && output.offset < input.offset + chunk_bytes) {
        const size_t rank = static_cast<size_t>(inter_rank_) * intra_size_ + intra_rank_;
        TORCH_CHECK(input.offset == output.offset + rank * chunk_bytes,
                    "An overlapping all-gather input must be the local rank's output shard");
    }
    auto stream = c10::cuda::getCurrentCUDAStream();

    auto intra_sync = [this, &buf_desc] () {
        RunWaitSeqNum(
            &buf_desc.intra_seq_num_host_,
            AsUint64(*buf_desc.intra_seq_num_),
            buf_desc.intra_peer_seq_nums_.AsPtrArray(),
            intra_size_,
            buf_desc.intra_copy_stream_
        );
    };

    bool first_stage = true;
    RunInterAllToAll(
        chunk_bytes, 0 /*input_buffer_offset*/,
        0 /*input_buffer_stride*/, chunk_bytes /* output_chunk_stride */,
        true, /*use_full_rank_for_output*/
        runtime_settings_.all_gather_receive_stages, /*num_stages_hint*/
        this, input, &buf_desc, AllToAllType::kAllGather,
        [&] () {
            CUDA_OR_DIE(cudaEventRecord(buf_desc.intra_copy_event_, stream));
            CUDA_OR_DIE(cudaStreamWaitEvent(buf_desc.intra_copy_stream_, buf_desc.intra_copy_event_));
            if (!buf_desc.intra_multicast_output_ || first_stage) {
                intra_sync();
                first_stage = false;
            }
        },
        [&](size_t begin_idx, size_t end_idx) {
            RunIntraFanoutUnsafe(chunk_bytes, buf_desc, begin_idx, end_idx, intra_size_, intra_rank_);
        },
        stream
    );

    // Sync to ensure everyone has finished their fanout
    intra_sync();

    CUDA_OR_DIE(cudaEventRecord(buf_desc.intra_copy_event_, buf_desc.intra_copy_stream_));
    CUDA_OR_DIE(cudaStreamWaitEvent(stream, buf_desc.intra_copy_event_));
}

void LightHandle::ReduceScatter(torch::Tensor data_buffer, torch::Tensor intermediate_buffer) {
    c10::cuda::CUDAGuard device_guard(allocator_->Device());
    const torch::ScalarType kDtype = torch::kBFloat16;
    auto io = allocator_->Resolve(data_buffer);
    auto intermediate = allocator_->Resolve(intermediate_buffer);
    auto& recv_desc = GetBufferDescriptor(intermediate_buffer);
    TORCH_CHECK(data_buffer.dtype() == kDtype, "ReduceScatter only supports bfloat16 tensors for now");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(io.Data()) % kPackAlignment == 0,
                "Reduce-scatter data must be ", kPackAlignment, "-byte aligned");
    const size_t chunk_bytes = GetChunkBytes(data_buffer.numel(), /*check_alignment=*/true, kDtype);
    TORCH_CHECK(inter_size_ == 1 || chunk_bytes <= std::numeric_limits<uint32_t>::max(),
                "Reduce-scatter shard exceeds the IB SGE length");
    TORCH_CHECK(
        intermediate.size >= chunk_bytes * inter_size_,
        "Reduce-scatter intermediate buffer is too small: need ", chunk_bytes * inter_size_,
        " bytes, got ", intermediate.size
    );
    // Resolve() bounds each region within its allocation, so these additions
    // cannot overflow. Distinct allocations and adjacent views are disjoint.
    TORCH_CHECK(
        &io.allocation != &intermediate.allocation ||
            io.offset + io.size <= intermediate.offset ||
            intermediate.offset + intermediate.size <= io.offset,
        "Reduce-scatter IO and intermediate buffers must not overlap"
    );

    auto stream = c10::cuda::getCurrentCUDAStream();
    const size_t column_offset = intra_rank_ * chunk_bytes;
    const size_t row_stride = intra_size_ * chunk_bytes;
    auto* column = static_cast<uint8_t*>(io.Data()) + column_offset;
    if (intra_size_ > 1) {
        auto& buf_desc = GetBufferDescriptor(data_buffer);
        if (runtime_settings_.use_low_contention_reduce_scatter) {
            int device_index = c10::cuda::current_device();
            torch::Device device(torch::kCUDA, device_index);
            auto options = torch::TensorOptions().dtype(torch::kInt8).device(device);

            auto tmp_buffer = torch::empty(chunk_bytes * intra_size_ * inter_size_, options);

            RunLowContentionIntraReduce(
                chunk_bytes,
                io.Data(), column,
                tmp_buffer.data_ptr(),
                &buf_desc.intra_seq_num_host_,
                AsUint64(*buf_desc.intra_seq_num_),
                buf_desc.intra_peer_outputs_.AsPtrArray(),
                buf_desc.intra_peer_seq_nums_.AsPtrArray(),
                inter_size_, intra_size_, intra_rank_,
                stream
            );
        } else {
            RunIntraReduce(
                chunk_bytes,
                io.Data(),
                column,
                &buf_desc.intra_seq_num_host_,
                AsUint64(*buf_desc.intra_seq_num_),
                buf_desc.intra_peer_outputs_.AsPtrArray(),
                buf_desc.intra_peer_seq_nums_.AsPtrArray(),
                inter_size_, intra_size_, intra_rank_,
                stream
            );
        }
    }
    if (inter_size_ == 1) {
        return;
    }
    RunInterAllToAll(
        chunk_bytes,
        column_offset, /*input_buffer_offset*/
        row_stride, /*input_buffer_stride*/
        chunk_bytes, /* output_chunk_stride */
        false, /*use_full_rank_for_output*/
        1, /*num_stages_hint*/
        this, io, &recv_desc, AllToAllType::kReduceScatter,
        {}, {},
        stream
    );
    RunReducePostprocessing(
        chunk_bytes,
        intermediate.Data(),
        column + inter_rank_ * row_stride,
        inter_rank_,
        inter_size_,
        stream
    );
}

void LightHandle::MuonAllToAll(torch::Tensor input_buffer, torch::Tensor output_buffer, Schema schema) {
    c10::cuda::CUDAGuard device_guard(allocator_->Device());
    auto input = allocator_->Resolve(input_buffer);
    auto& buf_desc = GetBufferDescriptor(output_buffer);

    for (const auto& send : schema.sends) {
        TORCH_CHECK(send.dst_rank < static_cast<size_t>(inter_size_), "Muon destination rank is out of range");
        TORCH_CHECK(send.src_offset <= input.size && send.num_bytes <= input.size - send.src_offset,
                    "Muon send exceeds the input buffer");
        const size_t capacity = send.dst_rank == static_cast<size_t>(inter_rank_)
            ? buf_desc.registered_output_.size
            : buf_desc.inter_peer_outputs_.at(send.dst_rank).size;
        TORCH_CHECK(send.dst_offset <= capacity && send.num_bytes <= capacity - send.dst_offset,
                    "Muon send exceeds destination output capacity");
    }
    for (size_t rank : schema.recv_ranks) {
        TORCH_CHECK(rank < static_cast<size_t>(inter_size_), "Muon receive rank is out of range");
    }

    schema.Sort(inter_rank_);
    RunMuonAllToAll(
        this,
        input,
        &buf_desc,
        std::move(schema),
        c10::cuda::getCurrentCUDAStream()
    );
}

void LightHandle::EnableProfiling() {
    std::lock_guard g{profiling_mutex_};
    LOG(INFO) << "Profiling is now enabled";
    profiling_enabled_ = true;
}

void LightHandle::ProcessProfilingEventsOnStream() {
    c10::cuda::CUDAGuard device_guard(allocator_->Device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    host_func_launcher_->launch(stream, DoProcessProfilingEvents, this);
}

void LightHandle::ProcessProfilingEvents() {
    std::vector<BufferInterProfilingData> profiling_events;

    {
        std::lock_guard g{profiling_mutex_};

        DLOG(INFO) << "Processing " << profiling_events_.size() << " events, profiling_enabled_ = " << profiling_enabled_;

        if (!profiling_enabled_) {
            return;
        }

        profiling_events_.swap(profiling_events);
    }

    if (!libkineto::api().isProfilerInitialized()) {
        return;
    }

    static constexpr int kMainStreamId = 23;
    static constexpr int kBaseStreamId = 10000;

    for (const auto& events : profiling_events) {
        auto kineto_events = std::make_unique<libkineto::CpuTraceBuffer>();

        kineto_events->span.startTime = libkineto::timeSinceEpoch(events.all_to_all_.first);
        kineto_events->span.endTime = libkineto::timeSinceEpoch(events.all_to_all_.second);
        kineto_events->gpuOpCount = 0;
        kineto_events->span.name = "YCCL";

        auto add_act = [&](const std::string& act_name, TimeSpan span, int stream_id) -> libkineto::GenericTraceActivity* {
            kineto_events->emplace_activity(kineto_events->span, libkineto::ActivityType::USER_ANNOTATION, act_name);
            libkineto::GenericTraceActivity* act = kineto_events->activities.back().get();
            act->startTime = libkineto::timeSinceEpoch(span.first);
            act->endTime = libkineto::timeSinceEpoch(span.second);
            act->device = 0;
            act->resource = stream_id;
            return act;
        };

        add_act("All-to-all", events.all_to_all_, kMainStreamId)->addMetadataQuoted(
            "Backend",
            [&] () {
                std::ostringstream backend_info;

                backend_info << "YCCL";
                std::string a2a_type{"unknown all-to-all"};
                switch (events.all_to_all_type_) {
                    case AllToAllType::kAllGather:
                        a2a_type = "AllGather";
                        break;
                    case AllToAllType::kReduceScatter:
                        a2a_type = "ReduceScatter";
                        break;
                    case AllToAllType::kMuon:
                        a2a_type = "Muon";
                        break;
                }

                char hostname[HOST_NAME_MAX + 1];
                gethostname(hostname, sizeof(hostname));

                backend_info
                    << " (" << a2a_type << ", "
                    << events.inter_size_ << " chunks of size " << events.chunk_bytes_ << ", "
                    << "from " << std::hex << events.input_addr_ << " to " << events.output_addr_ << ", "
                    << "on host " << hostname << ")";
                return backend_info.str();
            }()
        );

        add_act("All-to-all wait", events.all_to_all_wait_, kMainStreamId)->addMetadata(
            "last_peer_to_wait", events.last_peer_to_wait_
        );

        add_act("All-to-all send", events.all_to_all_send_, kMainStreamId);

        if (runtime_settings_.enable_raw_profiling) {
            for (size_t ii = 0; ii < events.recv_.size(); ++ii) {
                if (events.recv_iteration_[ii] == events.iteration_) {
                    add_act("Recv from peer #" + std::to_string(ii), events.recv_[ii], kBaseStreamId + ii);
                }
            }
            for (size_t ii = 0; ii < events.signal_peer_.size(); ++ii) {
                if (events.recv_iteration_[ii] == events.iteration_) {
                    add_act("Signal peer #" + std::to_string(ii), events.signal_peer_[ii], kBaseStreamId + ii);
                }
            }
            for (size_t ii = 0; ii < events.send_.size(); ++ii) {
                if (events.send_iteration_[ii] == events.iteration_) {
                    add_act("Send to peer #" + std::to_string(ii), events.send_[ii], kBaseStreamId + ii);
                }
            }
        }

        libkineto::api().activityProfiler().transferCpuTrace(std::move(kineto_events));
    }

    profiling_events.clear();
}

void LightHandle::UpdateRuntimeSettings(RuntimeSettings new_settings) {
    auto clamp_stages = [this](int64_t count) { return std::clamp<int64_t>(count, 1, inter_size_); };
    new_settings.all_gather_receive_stages = clamp_stages(new_settings.all_gather_receive_stages);
    if (auto& send_stages = new_settings.all_gather_send_stages) {
        send_stages = clamp_stages(*send_stages);
    }
    switch (new_settings.host_func_launcher) {
        case HostFuncLauncherType::kVanilla:
            if (rdma_flush_required_) {
                LOG(WARNING) << "YCCL on CUDA device " << allocator_->Device()
                    << ": GPU_DIRECT_RDMA_WRITES_ORDERING is below OWNER. "
                    << "The vanilla launcher cannot flush RDMA writes inside cudaLaunchHostFunc; "
                    << "RDMA data visibility is not guaranteed. Use the thread-based launcher "
                    << "on a device supporting host GPUDirect RDMA flush.";
            }
            host_func_launcher_ = vanilla_launcher_.get();
            break;
        case HostFuncLauncherType::kThreadBased:
            if (rdma_flush_required_ && !rdma_host_flush_supported_) {
                LOG(WARNING) << "YCCL on CUDA device " << allocator_->Device()
                    << ": GPU_DIRECT_RDMA_WRITES_ORDERING is below OWNER and host GPUDirect "
                    << "RDMA flush is not supported. The thread-based launcher will continue "
                    << "without flushing RDMA writes; RDMA data visibility is not guaranteed.";
            }
            host_func_launcher_ = thread_based_launcher_.get();
            break;
        default:
            TORCH_CHECK(false, "Unknown YCCL host function launcher type");
    }
    runtime_settings_ = new_settings;
}

RuntimeSettings LightHandle::GetRuntimeSettings() const {
    return runtime_settings_;
}

int LightHandle::InterSize() const {
    return inter_size_;
}

int LightHandle::IntraSize() const {
    return intra_size_;
}

LightHandle::OwnedQp::~OwnedQp() {
    if (qp_ != nullptr) {
        IB_OR_DIE(ibv_destroy_qp(qp_));
    }
}

void LightHandle::AddProfilingEvents(const BufferInterProfilingData& timestamps) {
    std::lock_guard g{profiling_mutex_};
    if (profiling_enabled_) {
        profiling_events_.push_back(timestamps);
    }
}

void LightHandle::MakeIbQps() {
    qps_.resize(inter_size_);

    for (size_t ii = 0; ii < qps_.size(); ++ii) {
        if (ii == static_cast<size_t>(inter_rank_)) {
            continue;
        }

        struct ibv_qp_init_attr_ex qp_init_attrs_ex;
        memset(&qp_init_attrs_ex, 0, sizeof(qp_init_attrs_ex));

        struct mlx5dv_qp_init_attr qp_init_attr_dv;
        memset(&qp_init_attr_dv, 0, sizeof(qp_init_attr_dv));


        qp_init_attrs_ex.send_cq = cq_;
        qp_init_attrs_ex.recv_cq = cq_;
        qp_init_attrs_ex.qp_type = IBV_QPT_RC;
        qp_init_attrs_ex.cap.max_send_wr = 3 + max_sends_;
        qp_init_attrs_ex.cap.max_recv_wr = 1;
        qp_init_attrs_ex.cap.max_send_sge = 1;
        qp_init_attrs_ex.cap.max_recv_sge = 1;

        qp_init_attrs_ex.pd = ib_ctx_->pd_;
        qp_init_attrs_ex.comp_mask |= IBV_QP_INIT_ATTR_PD;

#ifdef HAVE_MLX5DV_OOO_RECV_WRS
        // TODO: assert device vendor is mellanox!
        const bool supports_ooo = [&]() {
            {
                struct ibv_device_attr device_attr;
                memset(&device_attr, 0, sizeof(device_attr));
                IB_OR_DIE(ibv_query_device(ib_ctx_->ctx_, &device_attr));
                if (device_attr.vendor_id != kMellanoxVendorId) {
                    return false;
                }
            }
            struct mlx5dv_context qp_init_ctx_dv;
            memset(&qp_init_ctx_dv, 0, sizeof(qp_init_ctx_dv));
            qp_init_ctx_dv.comp_mask = MLX5DV_CONTEXT_MASK_OOO_RECV_WRS;
            IB_OR_DIE(mlx5dv_query_device(ib_ctx_->ctx_, &qp_init_ctx_dv));
            return static_cast<bool>(qp_init_ctx_dv.comp_mask & MLX5DV_CONTEXT_MASK_OOO_RECV_WRS);
        }();

        if (supports_ooo) {
            qp_init_attr_dv.create_flags |= MLX5DV_QP_CREATE_OOO_DP;
            qp_init_attr_dv.comp_mask |= MLX5DV_QP_INIT_ATTR_MASK_QP_CREATE_FLAGS;
        }
#else
        const bool supports_ooo = false;
#endif

        qps_[ii].qp_ = mlx5dv_create_qp(ib_ctx_->ctx_, &qp_init_attrs_ex, &qp_init_attr_dv);
        TORCH_CHECK(qps_[ii].qp_ != nullptr, "Failed to create a queue pair");

        struct ibv_qp_attr qp_attrs{};
        qp_attrs.qp_state = IBV_QPS_INIT;
        qp_attrs.port_num = kIbPort;
        qp_attrs.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
        // We don't use P_Key index, but it is required.
        IB_OR_DIE(ibv_modify_qp(qps_[ii].qp_, &qp_attrs, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS));

        LOG(INFO) << "Created QP " << qps_[ii].qp_->qp_num << " for inter peer " << ii << " with gpu #" << ib_ctx_->gpu_id_
                  << ", interface " << ib_ctx_->ib_name_ << ", and numa node " << ib_ctx_->numa_node_ << " supports ooo: " << supports_ooo;
    }
}

void LightHandle::EstablishIbConnections() {
    uint8_t ib_timeout = 20; // 4.3 sec, same as NCCL's default
    const char* ib_timeout_env = std::getenv("YCCL_IB_TIMEOUT");
    if (ib_timeout_env != nullptr) {
        ib_timeout = static_cast<uint8_t>(std::stoul(ib_timeout_env));
    }
    LOG(INFO) << "YCCL_IB_TIMEOUT=" << static_cast<uint32_t>(ib_timeout);

    std::vector<IbPeerContext> to_share(inter_size_);
    for (size_t ii = 0; ii < qps_.size(); ++ii) {
        if (ii == static_cast<size_t>(inter_rank_)) {
            continue;
        }
        auto& peer_ctx = to_share[ii];

        peer_ctx.lid_ = ib_ctx_->lid_;
        peer_ctx.mtu_ = ib_ctx_->mtu_;
        peer_ctx.qp_num_ = qps_[ii].qp_->qp_num;

        snprintf(peer_ctx.ib_name_, sizeof(peer_ctx.ib_name_), "%s", ib_ctx_->ib_name_.c_str());
        peer_ctx.gpu_id_ = ib_ctx_->gpu_id_;
        peer_ctx.numa_node_ = ib_ctx_->numa_node_;
    }

    peer_ib_ctxs_.resize(inter_size_);

    // Use frontend comm abstraction for alltoall
    inter_comm_->Alltoall(
        to_share.data(), sizeof(IbPeerContext),
        peer_ib_ctxs_.data(), sizeof(IbPeerContext)
    );

    for (size_t ii = 0; ii < peer_ib_ctxs_.size(); ++ii) {
        if (ii == static_cast<size_t>(inter_rank_)) {
            continue;
        }
        auto& peer_ctx = peer_ib_ctxs_[ii];
        LOG(INFO) << "Received peer context for inter peer " << ii << " with lid " << peer_ctx.lid_
                  << ", mtu " << peer_ctx.mtu_ << ", qp_num " << peer_ctx.qp_num_
                  << ", gpu_id " << peer_ctx.gpu_id_ << ", numa_node " << peer_ctx.numa_node_;

        ibv_qp_attr rtr_attrs{};
        rtr_attrs.qp_state = IBV_QPS_RTR;
        rtr_attrs.ah_attr.dlid = peer_ctx.lid_;
        rtr_attrs.ah_attr.port_num = kIbPort;
        rtr_attrs.ah_attr.sl = 1; // Boost our service level to avoid interference.
        rtr_attrs.path_mtu = peer_ctx.mtu_;
        rtr_attrs.dest_qp_num = peer_ctx.qp_num_;
        rtr_attrs.min_rnr_timer = 12; // 0.64 ms, same as NCCL
        IB_OR_DIE(ibv_modify_qp(
            qps_[ii].qp_, &rtr_attrs,
            // We don't care about some of those, but this is the minimum set of required flags.
            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER
        ));

        ibv_qp_attr rts_attrs{};
        rts_attrs.qp_state = IBV_QPS_RTS;
        rts_attrs.timeout = ib_timeout;
        rts_attrs.retry_cnt = 7; // same as NCCL
        rts_attrs.rnr_retry = 7; // same as NCCL
        IB_OR_DIE(ibv_modify_qp(
            qps_[ii].qp_, &rts_attrs,
            // See the comment for the ready-to-receive state above.
            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC
        ));
    }
}

size_t LightHandle::ConvertNumelToBytes(size_t numel, torch::ScalarType dtype) const {
    return numel * c10::elementSize(dtype);
}

size_t LightHandle::GetChunkBytes(size_t numel, bool check_alignment, torch::ScalarType dtype) const {
    TORCH_CHECK(
        numel % (inter_size_ * intra_size_) == 0,
        "Cannot use a buffer of size ", numel,
        " which is not divisible by inter_size=", inter_size_, " * intra_size=", intra_size_
    );

    const size_t chunk_numel = numel / (inter_size_ * intra_size_);
    const size_t chunk_bytes = ConvertNumelToBytes(chunk_numel, dtype);

    if (check_alignment) {
        TORCH_CHECK(
            chunk_bytes % kPackAlignment == 0,
            "The chunk size for one rank is ", chunk_numel,
            " which is not divisible by ", (kPackAlignment / torch::elementSize(dtype))
        );
    }

    return chunk_bytes;
}

size_t LightHandle::CreateBufferDescriptor(MemoryRegion output) {
    const size_t buf_desc_id = buffer_descs_.size();
    BufferDescriptor buf_desc(output);
    buf_desc.intra_seq_num_host_ = 0;
    buf_desc.intra_seq_num_ = AllocateZeroGpuBuffer(sizeof(uint64_t));

    buf_desc.inter_seq_num_recv_ = AllocateCpuIbBuffer(ib_ctx_->pd_, sizeof(uint64_t) * inter_size_);
    buf_desc.inter_seq_num_local_ = AllocateCpuIbBuffer(ib_ctx_->pd_, sizeof(uint64_t));

    TORCH_CHECK(AsUintptr(*buf_desc.intra_seq_num_) % sizeof(uint64_t) == 0);

    ExchangeBuffersIntra(buf_desc);
    ExchangeBuffersInter(buf_desc);
    AllocateInterAuxData(buf_desc);


    auto& registered = buffer_descs_.emplace_back(std::move(buf_desc));
    CUDA_OR_DIE(cudaStreamCreateWithFlags(&registered.intra_copy_stream_, cudaStreamNonBlocking));
    CUDA_OR_DIE(cudaEventCreateWithFlags(&registered.intra_copy_event_, cudaEventDisableTiming));

    return buf_desc_id;
}

void LightHandle::ExchangeBuffersIntra(BufferDescriptor& buf_desc) {
    const auto& output = buf_desc.registered_output_;
    const auto multicast = MulticastBuffer::Validate(*intra_comm_, *frontend_comm_, output);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(output.Data()) % kPackAlignment == 0,
                "YCCL output buffer must be ", kPackAlignment, "-byte aligned");
    buf_desc.intra_peer_outputs_ = output.allocation.Buffer().GetBuffer().ExchangeNvlinkBuffers<void>(
        *intra_comm_, kPackAlignment, output.offset, output.size);
    buf_desc.intra_multicast_output_ = MulticastBuffer::Create(
        *intra_comm_, *frontend_comm_, output, buf_desc.intra_peer_outputs_, multicast);
    buf_desc.intra_peer_seq_nums_ = (
        buf_desc.intra_seq_num_
            ->ExchangeNvlinkBuffers<uint64_t>(*intra_comm_, sizeof(uint64_t), 0, sizeof(uint64_t))
    );
}


void LightHandle::ExchangeBuffersInter(BufferDescriptor& buf_desc) {
    struct PeerData {
        IbPeerMemoryRegion output;
        IbPeerMemoryRegion seq_num;
    };
    std::vector<PeerData> in_peer_data(inter_size_);
    for (size_t ii = 0; ii < in_peer_data.size(); ++ii) {
        if (ii == static_cast<size_t>(inter_rank_)) {
            continue;
        }
        auto& pd = in_peer_data[ii];
        pd.output = IbPeerMemoryRegion{
            .addr = reinterpret_cast<uint64_t>(buf_desc.registered_output_.Data()),
            .rkey = buf_desc.registered_output_.Mr().rkey,
            .size = buf_desc.registered_output_.size,
        };
        pd.seq_num = IbPeerMemoryRegion{
            .addr = AsUintptr(*buf_desc.inter_seq_num_recv_) + sizeof(uint64_t) * ii,
            .rkey = buf_desc.inter_seq_num_recv_->Mr().rkey,
            .size = sizeof(uint64_t),
        };
    }

    std::vector<PeerData> out_peer_data(inter_size_);

    // Use frontend comm abstraction for alltoall
    inter_comm_->Alltoall(
        in_peer_data.data(), sizeof(PeerData),
        out_peer_data.data(), sizeof(PeerData)
    );

    buf_desc.inter_peer_outputs_.resize(out_peer_data.size());
    buf_desc.inter_peer_seq_nums_.resize(out_peer_data.size());
    for (size_t ii = 0; ii < out_peer_data.size(); ++ii) {
        if (ii == static_cast<size_t>(inter_rank_)) {
            continue;
        }
        auto& pd = out_peer_data[ii];
        buf_desc.inter_peer_outputs_[ii] = pd.output;
        buf_desc.inter_peer_seq_nums_[ii] = pd.seq_num;

        LOG(INFO) << "Received from inter peer: output = (" << reinterpret_cast<void*>(pd.output.addr)
                  << ", " << pd.output.rkey << ", " << pd.output.size << " bytes), seq_num = ("
                  << reinterpret_cast<void*>(pd.seq_num.addr) << ", " << pd.seq_num.rkey << ")";
    }
}

void LightHandle::AllocateInterAuxData(BufferDescriptor& buf_desc) {
    auto& ts = buf_desc.aux_data_.profiling_data_;
    ts.recv_.resize(inter_size_);
    ts.signal_peer_.resize(inter_size_);
    ts.send_.resize(inter_size_);

    ts.iteration_ = 0;
    ts.send_iteration_.assign(inter_size_, 0);
    ts.recv_iteration_.assign(inter_size_, 0);

    buf_desc.aux_data_.completions_.resize((3 + max_sends_) * inter_size_);
    buf_desc.aux_data_.sent_to_peer_.resize(inter_size_);
}

BufferDescriptor& LightHandle::GetBufferDescriptor(torch::Tensor data_buffer) {
    auto region = allocator_->Resolve(data_buffer);
    uintptr_t data_buffer_ptr = reinterpret_cast<uintptr_t>(region.Data());
    auto it = data_to_buf_desc_.find(data_buffer_ptr);
    TORCH_CHECK(it != data_to_buf_desc_.end(), "The output region at ", reinterpret_cast<void*>(data_buffer_ptr),
                " hasn't been registered with this LightHandle");
    auto& result = buffer_descs_[it->second];
    TORCH_CHECK(region.size <= result.registered_output_.size,
                "The output tensor is larger than its registered region");
    return result;
}

void LightHandle::PrepareSuspend() {
    c10::cuda::CUDAGuard device_guard(allocator_->Device());
    intra_comm_->Barrier();
    inter_comm_->Barrier();
    for (auto& buf_desc : buffer_descs_) {
        buf_desc.intra_multicast_output_.reset();
        buf_desc.intra_peer_outputs_ = {};
        intra_comm_->Barrier();  // just in case
    }
    intra_comm_->Barrier();
    inter_comm_->Barrier();
}

void LightHandle::FinishResume() {
    c10::cuda::CUDAGuard device_guard(allocator_->Device());
    for (auto& buf_desc : buffer_descs_) {
        ExchangeBuffersIntra(buf_desc);
        ExchangeBuffersInter(buf_desc);
    }
    intra_comm_->Barrier();
    inter_comm_->Barrier();
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("kPackAlignment") = py::int_(kPackAlignment);
    m.def("get_gpu_to_nic_mapping", &GetGpuToNicMapping,
          "Map each visible GPU UUID (GPU-...) to the selected InfiniBand device name, "
          "without opening devices or checking port state.");

    py::enum_<HostFuncLauncherType>(m, "HostFuncLauncherType")
        .value("VANILLA", HostFuncLauncherType::kVanilla)
        .value("THREAD_BASED", HostFuncLauncherType::kThreadBased)
        .export_values();

    py::class_<RuntimeSettings>(m, "RuntimeSettings")
        .def(py::init<>())
        .def_readwrite("all_gather_stages", &RuntimeSettings::all_gather_receive_stages)
        .def_property("all_gather_send_stages", &RuntimeSettings::AllGatherSendStages,
            [](RuntimeSettings& settings, std::optional<int64_t> stages) { settings.all_gather_send_stages = stages; },
            "Send stage count. Assign None to follow all_gather_stages.")
        .def_readwrite("enable_raw_profiling", &RuntimeSettings::enable_raw_profiling)
        .def_readwrite("use_low_contention_reduce_scatter", &RuntimeSettings::use_low_contention_reduce_scatter)
        .def_readwrite("host_func_launcher", &RuntimeSettings::host_func_launcher);

    pybind11::class_<SchemaSend>(m, "SchemaSend")
        .def(pybind11::init<size_t, size_t, size_t, size_t>(),
             py::arg("src_offset"),
             py::arg("num_bytes"),
             py::arg("dst_rank"),
             py::arg("dst_offset")
        )
        .def_readonly("src_offset", &SchemaSend::src_offset)
        .def_readonly("num_bytes", &SchemaSend::num_bytes)
        .def_readonly("dst_rank", &SchemaSend::dst_rank)
        .def_readonly("dst_offset", &SchemaSend::dst_offset);
    pybind11::class_<Schema>(m, "Schema")
        .def(pybind11::init<std::vector<SchemaSend>, std::vector<size_t>>(),
             py::arg("sends"),
             py::arg("recv_ranks")
        )
        .def_readonly("sends", &Schema::sends)
        .def_readonly("recv_ranks", &Schema::recv_ranks);

    py::class_<Allocator, std::shared_ptr<Allocator>>(m, "Allocator")
        .def(
            py::init<std::optional<int>>(),
            py::arg("device") = std::nullopt
        )
        .def(
            "allocate",
            &Allocator::Allocate,
            py::arg("num_bytes")
        )
        .def_property_readonly("device", &Allocator::Device)
        .def("suspend", &Allocator::Suspend)
        .def("resume", &Allocator::Resume);

    // GC tracking lets callers discover live handles without a global registry.
    py::class_<LightHandle>(m, "LightHandle", py::dynamic_attr())
        .def(
            py::init<
                int,
                int,
                std::shared_ptr<Allocator>,
                std::optional<int64_t>,
                c10::intrusive_ptr<c10d::ProcessGroup>,
                std::optional<int64_t>
            >(),
            py::arg("inter_color"),
            py::arg("intra_color"),
            py::kw_only(),
            py::arg("allocator"),
            py::arg("all_gather_stages") = std::nullopt,
            py::arg("pg") = nullptr,
            py::arg("all_gather_send_stages") = std::nullopt
        )
        .def_property_readonly("inter_size", &LightHandle::InterSize)
        .def_property_readonly("intra_size", &LightHandle::IntraSize)
        .def("register_for_output", &LightHandle::RegisterForOutput, py::arg("output_buffer"))
        .def("all_gather", &LightHandle::AllGather, py::arg("input_buffer"), py::arg("output_buffer"))
        .def(
            "reduce_scatter",
            &LightHandle::ReduceScatter,
            py::arg("io_buffer"),
            py::arg("intermediate_buffer")
        )
        .def(
            "muon_all_to_all",
            &LightHandle::MuonAllToAll,
            py::arg("input_buffer"),
            py::arg("output_buffer"),
            py::arg("schema")
        )
        .def("enable_profiling", &LightHandle::EnableProfiling)
        .def("process_profiling_events", &LightHandle::ProcessProfilingEvents)
        .def("process_profiling_events_on_stream", &LightHandle::ProcessProfilingEventsOnStream)
        .def("update_runtime_settings", &LightHandle::UpdateRuntimeSettings, py::arg("settings"))
        .def("get_runtime_settings", &LightHandle::GetRuntimeSettings);

}

}
