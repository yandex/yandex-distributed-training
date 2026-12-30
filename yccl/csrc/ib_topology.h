#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace yccl {
namespace topology {

/**
 * Device information abstraction for topology analysis.
 * This structure is hardware-independent and can be used for testing with mock data.
 * Use designated initializers: DeviceInfo{.id=0, .name="gpu0", ...}
 */
struct DeviceInfo {
    int id;                    // GPU or NIC ID
    std::string name;          // Device name (e.g., "mlx5_0", "gpu0")
    std::string pci_path;      // Full PCI path (e.g., "/sys/devices/pci0000:80/0000:80:01.0/...")
    int numa_node;             // NUMA node ID
};

/**
 * Result of GPU-to-NIC mapping computation.
 * Contains the validated topology group and the deterministic mapping.
 */
struct TopologyMapping {
    std::vector<int> gpu_ids;                  // Sorted GPU IDs in closest_gpus
    std::vector<int> nic_ids;                  // Sorted NIC IDs in closest_nics
    std::unordered_map<int, int> gpu_to_nic;   // GPU ID -> NIC ID mapping
    int numa_node;                             // Common NUMA node for all devices
};

/**
 * Calculate longest common prefix length between two PCI paths in tokens.
 * Tokens are separated by '/', ':', or '.'.
 * Higher value means devices are closer in the PCIe topology.
 *
 * Example: LongestCommonPrefixPciPath("/sys/devices/pci0000:00/0000:00:01.0",
 *                                      "/sys/devices/pci0000:00/0000:00:02.0") == 6
 * Tokens: ["sys", "devices", "pci0000", "00", "0000", "00"]
 *
 * @param path1 First PCI path
 * @param path2 Second PCI path
 * @return Number of matching tokens from the beginning (higher = closer)
 */
size_t LongestCommonPrefixPciPath(const std::string& path1, const std::string& path2);

/**
 * Find all target devices at maximum LCP (closest) from a source device.
 *
 * @param source_device_id ID of source device
 * @param source_devices Map of all source devices
 * @param target_devices Map of all target devices
 * @return Vector of target device IDs that have maximum LCP with source
 */
std::vector<int> FindClosestDevices(
    int source_device_id,
    const std::unordered_map<int, DeviceInfo>& source_devices,
    const std::unordered_map<int, DeviceInfo>& target_devices
);

/**
 * Find union of all target devices closest to any device in source set.
 * For each target device, finds its closest source devices, then returns union.
 *
 * @param source_device_ids IDs of source devices to consider
 * @param source_devices Map of all source devices
 * @param target_devices Map of all target devices
 * @return Vector of target device IDs that are closest to at least one source device
 */
std::vector<int> FindClosestDevicesFromSet(
    const std::vector<int>& source_device_ids,
    const std::unordered_map<int, DeviceInfo>& source_devices,
    const std::unordered_map<int, DeviceInfo>& target_devices
);

/**
 * Compute GPU-to-NIC mapping with robust closure-based validation.
 *
 * Algorithm:
 * 1. Find closest NICs to current GPU (closest_nics)
 * 2. Find closest GPUs to these NICs (closest_gpus)
 * 3. Validate current GPU is in closest_gpus
 * 4. Compute closure: find NICs closest to closest_gpus (closest_nics_closure)
 * 5. Validate closure consistency: closest_nics_closure == closest_nics
 * 6. Validate all devices share same NUMA node
 * 7. Validate all GPU-NIC distances are uniform
 * 8. If ensure_balanced=true, validate num_gpus % num_nics == 0
 * 9. Assign GPUs to NICs using round-robin: gpu_i -> nic_{i % num_nics}
 *
 * @param current_gpu_id ID of the current GPU requesting NIC assignment
 * @param all_gpus All GPU devices in the system
 * @param all_nics All NIC devices to consider
 * @param ensure_balanced If true, require num_gpus % num_nics == 0
 * @return TopologyMapping with validated topology group and GPU-to-NIC assignments
 * @throws c10::Error if topology validation fails
 */
TopologyMapping ComputeGpuToNicMapping(
    int current_gpu_id,
    const std::unordered_map<int, DeviceInfo>& all_gpus,
    const std::unordered_map<int, DeviceInfo>& all_nics,
    bool ensure_balanced = true
);

} // namespace topology
} // namespace yccl
