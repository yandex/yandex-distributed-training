#pragma once

#include <infiniband/verbs.h>
#include <infiniband/mlx5dv.h>

#include <cstdlib>
#include <map>
#include <string>
#include <memory>

namespace yccl {

constexpr int kIbPort = 1;

struct IbContext {
    IbContext(ibv_device* device, int gpu_id, int numa_node);
    ~IbContext();

    int gpu_id_;
    int numa_node_;
    std::string ib_name_;

    ibv_context* ctx_{};
    ibv_pd* pd_{};
    uint32_t lid_;
    ibv_mtu mtu_;
};

std::unique_ptr<IbContext> GetIbContext();
std::map<std::string, std::string> GetGpuToNicMapping();

}
