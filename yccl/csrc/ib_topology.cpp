#include "ib_topology.h"

#include <c10/util/Exception.h>
#include <c10/util/Logging.h>

#include <algorithm>
#include <set>
#include <sstream>
#include <unordered_set>

namespace yccl {
namespace topology {

// Note: this quite nonoptimal implementation, but it is easy to read, and
// is not called on a hot-path
size_t LongestCommonPrefixPciPath(const std::string& path1, const std::string& path2) {
    // Helper to check if character is a delimiter
    auto is_delimiter = [](char c) { return c == '/' || c == ':' || c == '.'; };

    // Tokenize both paths
    auto tokenize = [&is_delimiter](const std::string& path) {
        std::vector<std::string> tokens;
        std::string current_token;

        for (char c : path) {
            if (is_delimiter(c)) {
                if (!current_token.empty()) {
                    tokens.push_back(current_token);
                    current_token.clear();
                }
            } else {
                current_token += c;
            }
        }

        // Add last token if any
        if (!current_token.empty()) {
            tokens.push_back(current_token);
        }

        return tokens;
    };

    auto tokens1 = tokenize(path1);
    auto tokens2 = tokenize(path2);

    // Count matching tokens from the beginning
    size_t common_tokens = 0;
    const size_t min_tokens = std::min(tokens1.size(), tokens2.size());

    for (size_t i = 0; i < min_tokens; ++i) {
        if (tokens1[i] == tokens2[i]) {
            ++common_tokens;
        } else {
            break;
        }
    }

    return common_tokens;
}

std::vector<int> FindClosestDevices(
    int source_device_id,
    const std::unordered_map<int, DeviceInfo>& source_devices,
    const std::unordered_map<int, DeviceInfo>& target_devices
) {
    auto source_it = source_devices.find(source_device_id);
    TORCH_CHECK(source_it != source_devices.end(), "Source device ID ", source_device_id, " not found");

    const auto& source_device = source_it->second;

    if (target_devices.empty()) {
        return {};
    }

    // Build map of target_id -> LCP while finding best LCP
    std::unordered_map<int, size_t> target_to_lcs;
    size_t best_lcs = 0;

    for (const auto& [target_id, target_device] : target_devices) {
        size_t lcs = LongestCommonPrefixPciPath(source_device.pci_path, target_device.pci_path);
        target_to_lcs[target_id] = lcs;
        best_lcs = std::max(best_lcs, lcs);
    }

    // Collect all devices at best LCP
    std::vector<int> closest_ids;
    for (const auto& [target_id, lcs] : target_to_lcs) {
        if (lcs == best_lcs) {
            closest_ids.push_back(target_id);
        }
    }

    return closest_ids;
}

std::vector<int> FindClosestDevicesFromSet(
    const std::vector<int>& source_device_ids,
    const std::unordered_map<int, DeviceInfo>& source_devices,
    const std::unordered_map<int, DeviceInfo>& target_devices
) {
    std::unordered_set<int> result_set;
    for (int source_id : source_device_ids) {
        for (auto target_id : FindClosestDevices(source_id, source_devices, target_devices)) {
            result_set.insert(target_id);
        }
    }
    return std::vector<int>(result_set.begin(), result_set.end());
}

namespace {

// Helper to format a list of device IDs
std::string FormatDeviceIds(const std::vector<int>& ids) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << ids[i];
    }
    oss << "]";
    return oss.str();
}

// Helper to format device names
std::string FormatDeviceNames(
    const std::vector<int>& ids,
    const std::unordered_map<int, DeviceInfo>& devices
) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) oss << ", ";
        auto it = devices.find(ids[i]);
        if (it != devices.end()) {
            oss << it->second.name;
        } else {
            oss << "id:" << ids[i];
        }
    }
    oss << "]";
    return oss.str();
}

} // anonymous namespace

TopologyMapping ComputeGpuToNicMapping(
    int current_gpu_id,
    const std::unordered_map<int, DeviceInfo>& all_gpus,
    const std::unordered_map<int, DeviceInfo>& all_nics,
    bool ensure_balanced
) {
    auto current_gpu_it = all_gpus.find(current_gpu_id);
    TORCH_CHECK(current_gpu_it != all_gpus.end(), "Current GPU ID ", current_gpu_id, " not found in all_gpus");

    const auto& current_gpu = current_gpu_it->second;
    LOG(INFO) << "Computing NIC mapping for GPU " << current_gpu_id << " (" << current_gpu.name << ")";

    // Step 1: Find closest NICs to current GPU
    const std::vector<int> closest_nics = [&] () {
        std::vector<int> closest_nics = FindClosestDevices(current_gpu_id, all_gpus, all_nics);
        TORCH_CHECK(!closest_nics.empty(), "No NICs found for GPU ", current_gpu_id);

        LOG(INFO) << "Found " << closest_nics.size() << " closest NICs to GPU " << current_gpu_id
                  << ": " << FormatDeviceNames(closest_nics, all_nics);
        return closest_nics;
    }();

    // Step 2: Find closest GPUs to these NICs
    const std::vector<int> closest_gpus = [&] () {
        std::vector<int> closest_gpus = FindClosestDevicesFromSet(closest_nics, all_nics, all_gpus);
        TORCH_CHECK(!closest_gpus.empty(), "No GPUs found closest to the candidate NICs");

        LOG(INFO) << "Found " << closest_gpus.size() << " GPUs closest to these NICs: "
                  << FormatDeviceNames(closest_gpus, all_gpus);
        return closest_gpus;
    }();

    // Step 3: Validate current GPU is in closest_gpus
    [&]() {
        bool current_gpu_in_set = std::find(closest_gpus.begin(), closest_gpus.end(), current_gpu_id) != closest_gpus.end();
        TORCH_CHECK(
            current_gpu_in_set,
            "Failed to automatically assign NIC to GPU ", current_gpu_id, ":\n",
            "  Current GPU is not among the GPUs closest to the candidate NICs.\n",
            "  This indicates an inconsistent topology.\n",
            "  \n",
            "  Closest NICs to GPU ", current_gpu_id, ": ", FormatDeviceNames(closest_nics, all_nics), "\n",
            "  GPUs closest to these NICs: ", FormatDeviceNames(closest_gpus, all_gpus), "\n",
            "  \n",
            "  Please set NET_AFFINITY environment variable to manually specify NIC assignment."
        );
    }();

    // Step 4/5: Compute closure - find NICs closest to closest_gpus and validate closure consistency
    [&]() {
        std::vector<int> closest_nics_closure = FindClosestDevicesFromSet(closest_gpus, all_gpus, all_nics);

        LOG(INFO) << "Closure validation: NICs closest to closest_gpus: "
                << FormatDeviceNames(closest_nics_closure, all_nics);

        std::set<int> nics_set(closest_nics.begin(), closest_nics.end());
        std::set<int> nics_closure_set(closest_nics_closure.begin(), closest_nics_closure.end());

        TORCH_CHECK(
            nics_set == nics_closure_set,
            "Failed to automatically assign NIC to GPU ", current_gpu_id, ":\n",
            "  Topology closure validation failed.\n",
            "  \n",
            "  NICs closest to GPU ", current_gpu_id, ": ", FormatDeviceNames(closest_nics, all_nics), "\n",
            "  GPUs closest to these NICs: ", FormatDeviceNames(closest_gpus, all_gpus), "\n",
            "  NICs closest to these GPUs: ", FormatDeviceNames(closest_nics_closure, all_nics), "\n",
            "  \n",
            "  Expected closest_nics_closure == closest_nics, but they differ.\n",
            "  This indicates a complex or asymmetric topology.\n",
            "  \n",
            "  Please set NET_AFFINITY environment variable to manually specify NIC assignment."
        );
    }();

    // Step 6: Validate NUMA consistency
    [&]() {
        const int expected_numa_node = current_gpu.numa_node;
        for (int gpu_id : closest_gpus) {
            auto it = all_gpus.find(gpu_id);
            TORCH_CHECK(it != all_gpus.end(), "GPU ID ", gpu_id, " not found");
            const auto& gpu = it->second;

            TORCH_CHECK(
                gpu.numa_node == expected_numa_node,
                "Failed to automatically assign NIC to GPU ", current_gpu_id, ":\n",
                "  Not all GPUs in the topology group share the same NUMA node.\n",
                "  GPU ", gpu_id, " (", gpu.name, ") is on NUMA node ", gpu.numa_node,
                " but expected ", expected_numa_node, "\n",
                "  \n",
                "  Please set NET_AFFINITY environment variable to manually specify NIC assignment."
            );
        }

        for (int nic_id : closest_nics) {
            auto it = all_nics.find(nic_id);
            TORCH_CHECK(it != all_nics.end(), "NIC ID ", nic_id, " not found");
            const auto& nic = it->second;

            TORCH_CHECK(
                nic.numa_node == expected_numa_node,
                "Failed to automatically assign NIC to GPU ", current_gpu_id, ":\n",
                "  Not all NICs in the topology group share the same NUMA node.\n",
                "  NIC ", nic_id, " (", nic.name, ") is on NUMA node ", nic.numa_node,
                " but expected ", expected_numa_node, "\n",
                "  \n",
                "  Please set NET_AFFINITY environment variable to manually specify NIC assignment."
            );
        }

        LOG(INFO) << "NUMA validation passed: all devices on NUMA node " << expected_numa_node;
    }();

    // Step 7: Validate uniform distances
    // All GPU-NIC pairs within closest_gpus x closest_nics must have the same distance
    [&]() {
        size_t expected_lcs = 0;
        bool first = true;

        for (int gpu_id : closest_gpus) {
            auto gpu_it = all_gpus.find(gpu_id);
            const auto& gpu = gpu_it->second;

            for (int nic_id : closest_nics) {
                auto nic_it = all_nics.find(nic_id);
                const auto& nic = nic_it->second;

                size_t lcs = LongestCommonPrefixPciPath(gpu.pci_path, nic.pci_path);

                if (first) {
                    expected_lcs = lcs;
                    first = false;
                } else {
                    TORCH_CHECK(
                        lcs == expected_lcs,
                        "Failed to automatically assign NIC to GPU ", current_gpu_id, ":\n",
                        "  Not all GPU-NIC distances are equal within the topology group.\n",
                        "  GPU ", gpu_id, " (", gpu.name, ") to NIC ", nic_id, " (", nic.name,
                        ") has LCP length ", lcs, " but expected ", expected_lcs, "\n",
                        "  \n",
                        "  All distances between GPUs in closest_gpus and NICs in closest_nics must be identical.\n",
                        "  This ensures symmetric topology for optimal performance.\n",
                        "  \n",
                        "  Please set NET_AFFINITY environment variable to manually specify NIC assignment."
                    );
                }
            }
        }

        LOG(INFO) << "Distance uniformity validation passed: all GPU-NIC LCP lengths = " << expected_lcs;
    }();

    // Step 8: Validate balanced load (if required)
    [&] () {
        const size_t num_gpus = closest_gpus.size();
        const size_t num_nics = closest_nics.size();

        if (ensure_balanced) {
            TORCH_CHECK(
                num_gpus % num_nics == 0,
                "Failed to automatically assign NIC to GPU ", current_gpu_id, ":\n",
                "  Cannot evenly distribute GPUs across NICs.\n",
                "  \n",
                "  Number of GPUs: ", num_gpus, "\n",
                "  Number of NICs: ", num_nics, "\n",
                "  ", num_gpus, " % ", num_nics, " = ", (num_gpus % num_nics), " (must be 0 for balanced load)\n",
                "  \n",
                "  To allow unbalanced distribution, set: YCCL_ENSURE_BALANCED_NIC_LOAD=0\n",
                "  Or manually specify NIC assignment with NET_AFFINITY environment variable."
            );
            LOG(INFO) << "Balanced load validation passed: " << num_gpus << " GPUs evenly divisible by "
                    << num_nics << " NICs";
        } else {
            LOG(INFO) << "Balanced load check skipped (ensure_balanced=false): " << num_gpus
                    << " GPUs, " << num_nics << " NICs";
        }
    }();

    // Step 9: Create deterministic round-robin mapping
    return [&] () {
        std::vector<int> sorted_gpus = closest_gpus;
        std::vector<int> sorted_nics = closest_nics;
        std::sort(sorted_gpus.begin(), sorted_gpus.end());
        std::sort(sorted_nics.begin(), sorted_nics.end());

        TopologyMapping result;
        result.gpu_ids = sorted_gpus;
        result.nic_ids = sorted_nics;
        result.numa_node = current_gpu.numa_node;
        const size_t num_nics = closest_nics.size();

        // Round-robin assignment: gpu at index i -> nic at index (i % num_nics)
        for (size_t i = 0; i < sorted_gpus.size(); ++i) {
            int gpu_id = sorted_gpus[i];
            int nic_id = sorted_nics[i % num_nics];
            result.gpu_to_nic[gpu_id] = nic_id;

            auto gpu_it = all_gpus.find(gpu_id);
            auto nic_it = all_nics.find(nic_id);
            LOG(INFO) << "Mapping: GPU " << gpu_id << " (" << gpu_it->second.name << ") -> NIC "
                    << nic_id << " (" << nic_it->second.name << ")";
        }

        LOG(INFO) << "Successfully computed GPU-to-NIC mapping for GPU " << current_gpu_id
                << " -> NIC " << result.gpu_to_nic.at(current_gpu_id);

        return result;
    }();
}

} // namespace topology
} // namespace yccl
