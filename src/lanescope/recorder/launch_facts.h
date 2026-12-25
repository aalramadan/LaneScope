#pragma once

#include <cuda.h>
#include <dlfcn.h>
#include <unistd.h>

#include <cstddef>
#include <fstream>
#include <limits>
#include <string>

namespace lanescope {

// The application has loaded the CUDA driver already, so the tool needs no link to it. A
// loader such as Python's ctypes keeps the driver out of the global scope, which is why the
// lookup goes through a handle to the loaded library.
inline void* DriverSymbol(const char* name) {
    static void* const driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    return driver ? dlsym(driver, name) : nullptr;
}

// Return an attribute of a device, or -1 where the driver does not know it.
inline int DeviceAttribute(int attribute, CUdevice device) {
    using GetAttribute = CUresult (*)(int*, int, CUdevice);
    static const auto get = reinterpret_cast<GetAttribute>(DriverSymbol("cuDeviceGetAttribute"));
    int value = -1;
    if (get == nullptr || get(&value, attribute, device) != CUDA_SUCCESS) {
        return -1;
    }
    return value;
}

// Return an attribute of a kernel, or -1 where the driver does not know it.
inline int FunctionAttribute(int attribute, CUfunction function) {
    using GetAttribute = CUresult (*)(int*, int, CUfunction);
    static const auto get = reinterpret_cast<GetAttribute>(DriverSymbol("cuFuncGetAttribute"));
    int value = -1;
    if (get == nullptr || get(&value, attribute, function) != CUDA_SUCCESS) {
        return -1;
    }
    return value;
}

inline size_t DeviceMemory(CUdevice device) {
    using TotalMemory = CUresult (*)(size_t*, CUdevice);
    static const auto get = reinterpret_cast<TotalMemory>(DriverSymbol("cuDeviceTotalMem_v2"));
    size_t bytes = 0;
    if (get == nullptr || get(&bytes, device) != CUDA_SUCCESS) {
        return 0;
    }
    return bytes;
}

inline size_t HostMemory() {
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? static_cast<size_t>(pages) * static_cast<size_t>(page) : 0;
}

// Return the memory that the host can give without swapping, or 0 where Linux does not say.
inline size_t AvailableHostMemory() {
    std::ifstream file("/proc/meminfo");
    std::string name;
    size_t kilobytes = 0;
    while (file >> name >> kilobytes) {
        if (name == "MemAvailable:") {
            return kilobytes * 1024;
        }
        file.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return 0;
}

inline std::string ArchName(CUdevice device) {
    const int major = DeviceAttribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
    const int minor = DeviceAttribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
    return major < 0 || minor < 0 ? "sm_00" : "sm_" + std::to_string(major) + std::to_string(minor);
}

// Return the JSON members of the limits of a device that decide how many blocks share an SM,
// leaving out each limit that the driver does not know.
inline std::string DeviceLimitsJson(CUdevice device) {
    static const std::pair<const char*, int> kLimits[] = {
        {"shared_bytes_per_sm", CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR},
        {"shared_bytes_per_block", CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK},
        {"shared_bytes_per_block_optin", CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN},
        {"reserved_shared_bytes_per_block", CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK},
        {"threads_per_sm", CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR},
        {"blocks_per_sm", CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR},
        {"registers_per_sm", CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR},
        {"sm_count", CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT},
    };
    std::string json;
    for (const auto& [name, attribute] : kLimits) {
        const int value = DeviceAttribute(attribute, device);
        if (value >= 0) {
            json += std::string(json.empty() ? "" : ", ") + "\"" + name + "\": " + std::to_string(value);
        }
    }
    return "{" + json + "}";
}

// Return the JSON members of the shared memory and registers of a kernel, leaving out each
// one that the driver does not know. The register count is the compiled one, which the GPU
// may round up when it allocates registers for a launch, as Nsight Compute and the kernel
// timer report them.
inline std::string FunctionFactsJson(CUfunction function) {
    static const std::pair<const char*, int> kFacts[] = {
        {"static_shared_bytes", CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES},
        {"max_dynamic_shared_bytes", CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES},
        {"compiled_registers", CU_FUNC_ATTRIBUTE_NUM_REGS},
    };
    std::string json;
    for (const auto& [name, attribute] : kFacts) {
        const int value = FunctionAttribute(attribute, function);
        if (value >= 0) {
            json += std::string(", \"") + name + "\": " + std::to_string(value);
        }
    }
    return json;
}

// Return the JSON member of the blocks of a launch that the driver lets share an SM, or nothing
// where it gives none. The launch data leaves out dynamic shared memory, which counts as zero.
inline std::string ActiveBlocksJson(CUfunction function, int threads) {
    using ActiveBlocks = CUresult (*)(int*, CUfunction, int, size_t);
    static const auto get =
        reinterpret_cast<ActiveBlocks>(DriverSymbol("cuOccupancyMaxActiveBlocksPerMultiprocessor"));
    int blocks = 0;
    if (get == nullptr || get(&blocks, function, threads, 0) != CUDA_SUCCESS) {
        return "";
    }
    return ", \"max_active_blocks\": " + std::to_string(blocks);
}

}  // namespace lanescope
