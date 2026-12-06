#include "cubin.h"

#include <cupti.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>

namespace {

using u64 = unsigned long long;

constexpr int kFormatVersion = 1;
constexpr size_t kBufferBytes = size_t{8} << 20;
// A process that ends without exit handlers keeps the times of its last flush.
constexpr auto kFlushPeriod = std::chrono::milliseconds(100);

// Every kernel record since CUpti_ActivityKernel4 starts with the same fields up to the
// name, so this view reads the records of older and newer CUPTI versions alike.
using KernelRecord = CUpti_ActivityKernel4;

// The block size, the static and dynamic shared memory, and the registers of a launch.
using LaunchResources = std::tuple<int, int, int, int, int, int>;

struct KernelTimes {
    u64 launches = 0;
    u64 nanoseconds = 0;
    u64 shortest = 0;
    u64 longest = 0;
    std::map<LaunchResources, u64> resources;
};

// Never destroyed, since the flush thread can still run while the process exits.
std::mutex& times_lock = *new std::mutex;
std::map<std::string, KernelTimes>& kernels = *new std::map<std::string, KernelTimes>;
// The distinct modules, by a hash of their cubins, that hold a function of each name. A module
// that a new context or a reset loads again keeps its bytes and counts once.
std::map<std::string, std::set<size_t>, std::less<>>& modules_of_name =
    *new std::map<std::string, std::set<size_t>, std::less<>>;
u64 skipped = 0;
u64 dropped = 0;
pid_t owner_pid = 0;
std::atomic<bool> exiting{false};

void Warn(const std::string& message) {
    std::fprintf(stderr, "lanescope kernel timer: %s\n", message.c_str());
}

std::string JsonText(const std::string& text) {
    std::string out = "\"";
    for (const unsigned char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += static_cast<char>(c);
        } else if (c < 0x20) {
            char escaped[8];
            std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
            out += escaped;
        } else {
            out += static_cast<char>(c);
        }
    }
    return out + "\"";
}

void CUPTIAPI BufferRequested(uint8_t** buffer, size_t* size, size_t* max_records) {
    *size = kBufferBytes;
    *buffer = static_cast<uint8_t*>(std::aligned_alloc(8, kBufferBytes));
    *max_records = 0;
}

// The caller holds times_lock. A file without "exited": true ends at the last flush.
void WriteTimesLocked(bool exited) {
    const char* base = std::getenv("LANESCOPE_KERNEL_TIMES");
    if (base == nullptr || *base == '\0') return;
    std::string text = "{\"format\": " + std::to_string(kFormatVersion) +
                       ", \"pid\": " + std::to_string(owner_pid) +
                       ", \"exited\": " + (exited ? "true" : "false") +
                       ", \"skipped\": " + std::to_string(skipped) +
                       ", \"dropped\": " + std::to_string(dropped) + ", \"kernels\": {";
    bool first = true;
    for (const auto& [name, times] : kernels) {
        std::string resources;
        for (const auto& [launch, count] : times.resources) {
            const auto& [x, y, z, static_shared, dynamic_shared, registers] = launch;
            resources += std::string(resources.empty() ? "" : ", ") + "{\"block\": [" + std::to_string(x) + ", " +
                         std::to_string(y) + ", " + std::to_string(z) +
                         "], \"static_shared_bytes\": " + std::to_string(static_shared) +
                         ", \"dynamic_shared_bytes\": " + std::to_string(dynamic_shared) +
                         ", \"registers\": " + std::to_string(registers) +
                         ", \"launches\": " + std::to_string(count) + "}";
        }
        const auto modules = modules_of_name.find(name);
        text += (first ? "" : ", ") + JsonText(name) +
                ": {\"launches\": " + std::to_string(times.launches) +
                ", \"nanoseconds\": " + std::to_string(times.nanoseconds) +
                ", \"shortest\": " + std::to_string(times.shortest) +
                ", \"longest\": " + std::to_string(times.longest) +
                ", \"modules\": " + std::to_string(modules == modules_of_name.end() ? 1 : modules->second.size()) +
                ", \"launch_resources\": [" + resources + "]}";
        first = false;
    }
    text += "}}\n";
    const std::string path = std::string(base) + "." + std::to_string(owner_pid);
    const std::string staged = path + ".part";
    FILE* file = std::fopen(staged.c_str(), "w");
    if (file == nullptr) {
        Warn("cannot write " + staged);
        return;
    }
    const bool written = std::fwrite(text.data(), 1, text.size(), file) == text.size();
    if (std::fclose(file) != 0 || !written || std::rename(staged.c_str(), path.c_str()) != 0) {
        Warn("cannot write " + path);
    }
}

void CUPTIAPI BufferCompleted(CUcontext context, uint32_t stream, uint8_t* buffer, size_t,
                              size_t valid) {
    std::lock_guard<std::mutex> guard(times_lock);
    bool changed = false;
    CUpti_Activity* record = nullptr;
    while (cuptiActivityGetNextRecord(buffer, valid, &record) == CUPTI_SUCCESS) {
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        changed = true;
        const auto* kernel = reinterpret_cast<const KernelRecord*>(record);
        if (kernel->end == 0 || kernel->end < kernel->start || kernel->name == nullptr) {
            ++skipped;
            continue;
        }
        const u64 duration = kernel->end - kernel->start;
        KernelTimes& times = kernels[kernel->name];
        times.shortest = times.launches ? std::min(times.shortest, duration) : duration;
        times.longest = std::max(times.longest, duration);
        times.nanoseconds += duration;
        ++times.launches;
        ++times.resources[{kernel->blockX, kernel->blockY, kernel->blockZ, kernel->staticSharedMemory,
                           kernel->dynamicSharedMemory, kernel->registersPerThread}];
    }
    size_t lost = 0;
    if (cuptiActivityGetNumDroppedRecords(context, stream, &lost) == CUPTI_SUCCESS) dropped += lost;
    std::free(buffer);
    // A forked child holds a copy of the times of its parent, which the parent writes.
    if ((changed || lost) && !exiting && getpid() == owner_pid) WriteTimesLocked(false);
}

// The periodic flush of CUPTI returns only full buffers, which a short run never fills.
void FlushOnPeriod() {
    while (!exiting) {
        std::this_thread::sleep_for(kFlushPeriod);
        if (!exiting) cuptiActivityFlushAll(0);
    }
}

// Kernels of the same name in several modules share one row of times, which the count of
// their modules lets a reader flag.
void CUPTIAPI CountModules(void*, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void* data) {
    if (domain != CUPTI_CB_DOMAIN_RESOURCE || id != CUPTI_CBID_RESOURCE_MODULE_LOADED) return;
    const auto* resource = static_cast<const CUpti_ResourceData*>(data);
    const auto* module = static_cast<const CUpti_ModuleResourceData*>(resource->resourceDescriptor);
    if (module->pCubin == nullptr) return;
    const size_t cubin = std::hash<std::string_view>{}(std::string_view(module->pCubin, module->cubinSize));
    std::lock_guard<std::mutex> guard(times_lock);
    lanescope::ForEachFunctionName(module->pCubin, module->cubinSize, [cubin](std::string_view name) {
        auto found = modules_of_name.find(name);
        if (found == modules_of_name.end()) {
            found = modules_of_name.emplace(std::string(name), std::set<size_t>{}).first;
        }
        found->second.insert(cubin);
    });
}

void WriteTimes() {
    if (getpid() != owner_pid) return;
    exiting = true;
    cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    std::lock_guard<std::mutex> guard(times_lock);
    WriteTimesLocked(true);
}

}  // namespace

extern "C" int InitializeInjection(void) {
    owner_pid = getpid();
    const char* text = nullptr;
    CUptiResult result = cuptiActivityRegisterCallbacks(BufferRequested, BufferCompleted);
    if (result == CUPTI_SUCCESS) result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    if (result != CUPTI_SUCCESS) {
        cuptiGetResultString(result, &text);
        Warn(std::string("CUPTI cannot time kernels: ") + (text ? text : "unknown error"));
        return 0;
    }
    CUpti_SubscriberHandle subscriber;
    if (cuptiSubscribe(&subscriber, CountModules, nullptr) != CUPTI_SUCCESS ||
        cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED) !=
            CUPTI_SUCCESS) {
        Warn("CUPTI cannot count the modules of each kernel name");
    }
    {
        // A process that ends before its first flush still counts as one without an exit handler.
        std::lock_guard<std::mutex> guard(times_lock);
        WriteTimesLocked(false);
    }
    std::atexit(WriteTimes);
    std::thread(FlushOnPeriod).detach();
    return 1;
}
