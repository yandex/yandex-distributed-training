#include "ib_context.h"

#include "ib_topology.h"
#include "safe_wrappers.h"

#include <ATen/DynamicLibrary.h>
#include <c10/util/Exception.h>
#include <c10/util/Logging.h>
#include <nvml.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <regex>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

template <typename F>
auto ReadFile(const std::string& file_name, F&& f) {
    std::ifstream file{file_name};
    TORCH_CHECK(file.is_open(), "Opening ", file_name, " failed: ", strerror(errno));
    return f(file);
}

int ReadIntFromFile(const fs::path& file_name) {
    return ReadFile(file_name, [&](std::ifstream& file) {
        int res;
        TORCH_CHECK(file >> res, "Reading an integer from ", file_name, " failed");
        return res;
    });
}

bool IsInfinibandLinkLayer(const fs::path& file_name) {
    return ReadFile(file_name, [&](std::ifstream& file) {
        std::string link_layer;
        TORCH_CHECK(file >> link_layer, "Reading the link layer from ", file_name, " failed");
        LOG(INFO) << "Link layer for file " << file_name << " is " << link_layer;
        return link_layer == "InfiniBand";
    });
}

std::optional<std::string> GetWantedIbDevice(int device_id) {
    // An escape hatch for manually assigning IB interfaces to GPUs.
    // Should normally never be needed, but better safe than sorry.
    const char* net_affinity = getenv("NET_AFFINITY");
    if (net_affinity == nullptr) {
        return std::nullopt;
    }

    std::stringstream ss{net_affinity};
    std::string ib_device;
    for (int ii = 0; ii <= device_id; ++ii) {
        // e.g., NET_AFFINITY="mlx5_0:mlx5_1:mlx5_3:mlx5_4:mlx5_7:mlx5_8:mlx5_5:mlx5_6"
        if (!std::getline(ss, ib_device, ':')) {
            return std::nullopt;
        }
    }
    return ib_device;
}

}

namespace yccl {

IbContext::IbContext(ibv_device* device, int gpu_id, int numa_node)
    : gpu_id_(gpu_id)
    , numa_node_(numa_node)
    , ib_name_(device->name)
{
    ctx_ = ibv_open_device(device);
    TORCH_CHECK(ctx_ != nullptr, "Failed to open IB device ", device->name);

    pd_ = ibv_alloc_pd(ctx_);
    TORCH_CHECK(pd_ != nullptr, "Failed to allocate a protection domain");

    ibv_port_attr port_attrs{};
    IB_OR_DIE(ibv_query_port(ctx_, kIbPort, &port_attrs));

    TORCH_CHECK(
        port_attrs.state == IBV_PORT_ACTIVE && port_attrs.link_layer == IBV_LINK_LAYER_INFINIBAND,
        "Port ", kIbPort, " is not a valid IB port"
    );

    lid_ = port_attrs.lid;
    mtu_ = port_attrs.active_mtu;
}

IbContext::~IbContext() {
    try {
        if (pd_ != nullptr) {
            IB_OR_DIE(ibv_dealloc_pd(pd_));
        }
        if (ctx_ != nullptr) {
            TORCH_CHECK(ibv_close_device(ctx_) == 0);
        }
    } catch (const std::exception& ex) {
        LOG(ERROR) << "Exception when destroying an IB context: " << ex.what();
    } catch (...) {
        LOG(ERROR) << "Unexpected exception when destroying an IB context";
    }
}

namespace {

std::string GetCudaPciBusId(int gpu_id) {
    char bus_id[32];
    CUDA_OR_DIE(cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), gpu_id));
    std::string bdf(bus_id);
    std::transform(bdf.begin(), bdf.end(), bdf.begin(), [](unsigned char ch) { return std::tolower(ch); });
    return bdf;
}

// CPU preflight imports yccl without NVML. Load it only for the UUID query.
class Nvml {
public:
    Nvml() {
        Check(nvmlInit_v2_());
    }

    ~Nvml() {
        nvmlShutdown_();
    }

    std::string GetGpuUuid(int gpu_id) const {
        nvmlDevice_t device;
        Check(nvmlDeviceGetHandleByPciBusId_v2_(GetCudaPciBusId(gpu_id).c_str(), &device));
        char uuid[NVML_DEVICE_UUID_BUFFER_SIZE];
        Check(nvmlDeviceGetUUID_(device, uuid, sizeof(uuid)));
        return uuid;
    }

private:
    void Check(nvmlReturn_t result) const {
        TORCH_CHECK(result == NVML_SUCCESS, "NVML failure: ", nvmlErrorString_(result));
    }

    at::DynamicLibrary library_{"libnvidia-ml.so.1"};
#define YCCL_NVML_SYMBOL(name) decltype(&name) name##_ = reinterpret_cast<decltype(&name)>(library_.sym(#name))
    YCCL_NVML_SYMBOL(nvmlInit_v2);
    YCCL_NVML_SYMBOL(nvmlShutdown);
    YCCL_NVML_SYMBOL(nvmlDeviceGetHandleByPciBusId_v2);
    YCCL_NVML_SYMBOL(nvmlDeviceGetUUID);
    YCCL_NVML_SYMBOL(nvmlErrorString);
#undef YCCL_NVML_SYMBOL
};

int ReadNvidiaDeviceMinor(const fs::path& gpu) {
    return ReadFile(gpu / "information", [&](std::ifstream& file) {
        const std::string prefix = "Device Minor:";
        std::string line;
        while (std::getline(file, line)) {
            if (line.starts_with(prefix)) {
                std::istringstream value(line.substr(prefix.size()));
                int minor;
                if (value >> minor && minor >= 0) {
                    return minor;
                }
                break;
            }
        }
        TORCH_CHECK(false, "Missing or invalid Device Minor in ", gpu / "information");
    });
}

std::vector<std::string> GetAccessibleGpuBusIds() {
    // A container can expose fewer device nodes than the driver lists in /proc.
    // This assumes /dev reflects the allocation, including GPUs masked by CUDA.
    std::vector<std::string> bus_ids;
    for (const auto& gpu : fs::directory_iterator("/proc/driver/nvidia/gpus")) {
        const auto device = "/dev/nvidia" + std::to_string(ReadNvidiaDeviceMinor(gpu.path()));
        if (fs::exists(device)) {
            bus_ids.push_back(gpu.path().filename().string());
        }
    }
    std::sort(bus_ids.begin(), bus_ids.end());
    return bus_ids;
}

std::unordered_map<int, topology::DeviceInfo> DiscoverAllGpus(const std::vector<std::string>& bus_ids) {
    std::unordered_map<int, topology::DeviceInfo> gpus;
    for (size_t i = 0; i < bus_ids.size(); ++i) {
        const int gpu_id = static_cast<int>(i);
        const auto& pci_bus_id = bus_ids[i];
        // E.g., /sys/bus/pci/drivers/nvidia/0000:82:00.0
        const auto gpu_device_dir = fs::path{"/sys/bus/pci/drivers/nvidia"} / pci_bus_id;
        // The full path from /sys/devices/, e.g., /sys/bus/pci/drivers/nvidia/0000:82:00.0 -> /sys/devices/pci0000:80/0000:80:01.0/0000:82:00.0
        const auto gpu_pci_path = fs::canonical(gpu_device_dir);
        const auto gpu_numa_node_file_path = gpu_device_dir / "numa_node";
        int gpu_numa_node = ReadIntFromFile(gpu_numa_node_file_path);

        gpus[gpu_id] = topology::DeviceInfo{
            .id = gpu_id,
            .name = std::string("gpu") + std::to_string(gpu_id),
            .pci_path = gpu_pci_path.string(),
            .numa_node = gpu_numa_node
        };

        LOG(INFO) << "Discovered GPU " << gpu_id << " on NUMA node " << gpu_numa_node
                  << " at " << gpu_pci_path;
    }

    return gpus;
}

// Helper structure to store NIC device information with ibv_device pointer
struct NicDeviceEntry {
    topology::DeviceInfo info;
    ibv_device* device_ptr;
};

// Helper to discover matching NICs on a specific NUMA node
// Returns vector of NIC entries sorted by PCI path for stable ID assignment
std::vector<NicDeviceEntry> DiscoverNicsOnNumaNode(int numa_node, ibv_device** device_list, const std::regex& nic_re) {
    std::vector<NicDeviceEntry> nics;

    for (size_t d = 0; device_list[d] != nullptr; ++d) {
        std::string device_name = device_list[d]->name;
        if (!std::regex_match(device_name, nic_re)) {
            continue;
        }

        // E.g., /sys/class/infiniband/mlx5_0
        const auto device_dir = fs::path{"/sys/class/infiniband"} / device_name;

        // E.g., /sys/class/infiniband/mlx5_0/ports/1/link_layer
        if (!IsInfinibandLinkLayer(device_dir / "ports" / std::to_string(kIbPort) / "link_layer")) {
            continue;
        }

        // E.g., /sys/class/infiniband/mlx5_0/device/numa_node
        const auto ib_device_numa_node_file_path = device_dir / "device" / "numa_node";
        int ib_numa_node = ReadIntFromFile(ib_device_numa_node_file_path);

        if (ib_numa_node != numa_node) {
            continue;
        }

        // The full path from /sys/devices, e.g. /sys/class/infiniband/mlx5_0/device -> /sys/devices/pci0000:a4/0000:a4:04.0/0000:a9:00.0
        const auto nic_pci_path = fs::canonical(device_dir / "device");

        nics.push_back(NicDeviceEntry{
            .info = topology::DeviceInfo{
                .id = -1,  // Placeholder, will be assigned after sorting
                .name = device_name,
                .pci_path = nic_pci_path.string(),
                .numa_node = ib_numa_node
            },
            .device_ptr = device_list[d]
        });

        LOG(INFO) << "Discovered NIC " << device_name << " on NUMA node " << ib_numa_node
                  << " at " << nic_pci_path;
    }

    // Sort by PCI path for stable ID assignment
    std::sort(nics.begin(), nics.end(), [](const NicDeviceEntry& a, const NicDeviceEntry& b) {
        return a.info.pci_path < b.info.pci_path;
    });

    // Assign IDs based on sorted order
    for (size_t i = 0; i < nics.size(); ++i) {
        nics[i].info.id = static_cast<int>(i);
        LOG(INFO) << "Assigned ID " << i << " to NIC " << nics[i].info.name;
    }

    return nics;
}

auto ListIbDevices() {
    auto** devices = ibv_get_device_list(nullptr);
    TORCH_CHECK(devices != nullptr, "Failed to list IB devices: ", strerror(errno));
    return std::unique_ptr<ibv_device*[], decltype(&ibv_free_device_list)>(devices, ibv_free_device_list);
}

struct SelectedNic {
    ibv_device* device;  // Borrowed from the caller's device list.
    int numa_node;
};

SelectedNic SelectNic(int gpu_id, ibv_device** devices) {
    // Check for NET_AFFINITY escape hatch
    auto wanted_ib_device = GetWantedIbDevice(gpu_id);
    if (wanted_ib_device.has_value()) {
        // Manual NIC assignment via NET_AFFINITY
        LOG(INFO) << "NET_AFFINITY specified NIC " << *wanted_ib_device << " for GPU " << gpu_id;

        ibv_device* selected_device = nullptr;
        for (size_t d = 0; devices[d] != nullptr; ++d) {
            if (strcmp(devices[d]->name, wanted_ib_device->c_str()) == 0) {
                selected_device = devices[d];
                break;
            }
        }

        TORCH_CHECK(selected_device != nullptr,
                    "NET_AFFINITY specified NIC ", *wanted_ib_device,
                    " for GPU ", gpu_id, " but device not found");

        // Get NUMA node for the selected device
        const auto device_dir = fs::path{"/sys/class/infiniband"} / selected_device->name;
        const auto numa_node_file_path = device_dir / "device" / "numa_node";
        int numa_node = ReadIntFromFile(numa_node_file_path);

        return {selected_device, numa_node};
    }

    // Automatic NIC selection using topology module
    LOG(INFO) << "Using automatic NIC selection for GPU " << gpu_id;

    const char* nic_re_env = std::getenv("YCCL_EXPERIMENTAL_NIC_RE");
    const std::string nic_re_pattern = nic_re_env != nullptr ? nic_re_env : "mlx.*";
    std::regex nic_re;
    try {
        nic_re.assign(nic_re_pattern);
    } catch (const std::regex_error& ex) {
        TORCH_CHECK(false, "Invalid YCCL_EXPERIMENTAL_NIC_RE='", nic_re_pattern, "': ", ex.what());
    }
    LOG(INFO) << "YCCL_EXPERIMENTAL_NIC_RE=" << nic_re_pattern;

    const char* disable_accessible_topology = std::getenv("YCCL_EXPERIMENTAL_DISABLE_ACCESSIBLE_GPU_TOPOLOGY");
    std::vector<std::string> bus_ids;
    int topology_id = gpu_id;
    if (disable_accessible_topology == nullptr || std::string_view(disable_accessible_topology) != "1") {
        bus_ids = GetAccessibleGpuBusIds();
        const auto current_bdf = GetCudaPciBusId(gpu_id);
        const auto it = std::find(bus_ids.begin(), bus_ids.end(), current_bdf);
        TORCH_CHECK(it != bus_ids.end(), "Current CUDA device ", gpu_id, " at ", current_bdf,
                    " is absent from the accessible GPU inventory");
        topology_id = static_cast<int>(it - bus_ids.begin());
        LOG(INFO) << "Using accessible GPU topology with " << bus_ids.size() << " GPUs for cuda:" << gpu_id
                  << " at " << current_bdf;
    } else {
        int count;
        CUDA_OR_DIE(cudaGetDeviceCount(&count));
        for (int ordinal = 0; ordinal < count; ++ordinal) {
            bus_ids.push_back(GetCudaPciBusId(ordinal));
        }
    }
    const auto all_gpus = DiscoverAllGpus(bus_ids);
    int gpu_numa_node = all_gpus.at(topology_id).numa_node;

    // Discover NICs on the same NUMA node
    auto nic_entries = DiscoverNicsOnNumaNode(gpu_numa_node, devices, nic_re);

    TORCH_CHECK(!nic_entries.empty(),
                "Failed to find any IB devices for GPU ", gpu_id,
                " on NUMA node ", gpu_numa_node,
                " matching YCCL_EXPERIMENTAL_NIC_RE='", nic_re_pattern, "'");

    // Convert NIC entries to unordered_map for topology module
    std::unordered_map<int, topology::DeviceInfo> all_nics;
    for (const auto& entry : nic_entries) {
        all_nics[entry.info.id] = entry.info;
    }

    // Read YCCL_ENSURE_BALANCED_NIC_LOAD environment variable (default=1)
    bool ensure_balanced = true;
    const char* ensure_balanced_env = getenv("YCCL_ENSURE_BALANCED_NIC_LOAD");
    if (ensure_balanced_env != nullptr) {
        ensure_balanced = (std::string(ensure_balanced_env) != "0");
    }
    LOG(INFO) << "YCCL_ENSURE_BALANCED_NIC_LOAD=" << (ensure_balanced ? "1" : "0");

    // Compute GPU-to-NIC mapping using topology module
    auto mapping = topology::ComputeGpuToNicMapping(topology_id, all_gpus, all_nics, ensure_balanced);

    // Find the NIC assigned to current GPU
    int assigned_nic_id = mapping.gpu_to_nic.at(topology_id);

    // Find the corresponding ibv_device pointer
    ibv_device* selected_device = nullptr;
    for (const auto& entry : nic_entries) {
        if (entry.info.id == assigned_nic_id) {
            selected_device = entry.device_ptr;
            LOG(INFO) << "Selected NIC " << entry.info.name << " (id=" << assigned_nic_id
                      << ") for cuda:" << gpu_id << " at " << bus_ids[topology_id];
            break;
        }
    }

    TORCH_CHECK(selected_device != nullptr,
                "Internal error: assigned NIC ID ", assigned_nic_id, " not found in NIC entries");

    return {selected_device, gpu_numa_node};
}

}  // namespace

std::unique_ptr<IbContext> GetIbContext() {
    int gpu_id;
    CUDA_OR_DIE(cudaGetDevice(&gpu_id));
    auto devices = ListIbDevices();
    const auto nic = SelectNic(gpu_id, devices.get());
    return std::make_unique<IbContext>(nic.device, gpu_id, nic.numa_node);
}

std::map<std::string, std::string> GetGpuToNicMapping() {
    int count;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice) {
        // A CUDA mask can hide every GPU. Clear the handled runtime error.
        (void)cudaGetLastError();
        return {};
    }
    CUDA_OR_DIE(status);
    if (count == 0) {
        return {};
    }

    const Nvml nvml;
    auto devices = ListIbDevices();
    std::map<std::string, std::string> mapping;
    for (int gpu_id = 0; gpu_id < count; ++gpu_id) {
        const auto nic = SelectNic(gpu_id, devices.get());
        const auto uuid = nvml.GetGpuUuid(gpu_id);
        const auto [it, inserted] = mapping.emplace(uuid, nic.device->name);
        TORCH_CHECK(inserted, "Duplicate GPU UUID ", uuid, " for cuda:", gpu_id);
    }
    return mapping;
}

}
