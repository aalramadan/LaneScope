#include "cubin.h"
#include "launch_facts.h"
#include "record.h"

#include <sanitizer.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using lanescope::Counters;
using lanescope::LaunchHeader;
using lanescope::Record;
using lanescope::u32;
using lanescope::u64;

constexpr int kFormatVersion = 1;
// Pinned host memory that the buffers of unfinished and saved launches may hold together, at
// most, and never past a quarter of the memory of the device or of the host.
constexpr size_t kPinnedBytes = size_t{1} << 30;
// A wait for unfinished launches ends once their threads stop exiting for this long.
constexpr auto kStallTime = std::chrono::seconds(2);
constexpr auto kLongestWait = std::chrono::seconds(30);
// How long a launch waits for earlier launches to finish and leave room for its buffer.
constexpr auto kRoomWait = std::chrono::seconds(10);
// The manifest names at most this many of the kernels that the program launched.
constexpr size_t kListedKernels = 100;

void Warn(const std::string& message) {
    std::fprintf(stderr, "lanescope recorder: %s\n", message.c_str());
}

std::string ResultText(SanitizerResult result) {
    const char* text = nullptr;
    sanitizerGetResultString(result, &text);
    return text ? text : "unknown error";
}

bool SanitizerSucceeded(SanitizerResult result, const std::string& action) {
    if (result == SANITIZER_SUCCESS) {
        return true;
    }
    Warn(action + " failed: " + ResultText(result));
    return false;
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

std::string JsonTriple(const u32 (&values)[3]) {
    return "[" + std::to_string(values[0]) + ", " + std::to_string(values[1]) + ", " +
           std::to_string(values[2]) + "]";
}

// Parse a whole decimal count that fits in 64 bits.
bool ParseCount(const std::string& text, u64* value) {
    if (text.empty() || text[0] < '0' || text[0] > '9') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(text.c_str(), &end, 10);
    if (errno == ERANGE || *end != '\0') {
        return false;
    }
    *value = parsed;
    return true;
}

struct Settings {
    std::string out_dir;
    std::string patches;
    u32 capacity = 1u << 18;
    u64 cta_first = 0;
    u64 cta_count = 64;
    std::string kernel_filter;
    // Launches recorded per kernel, where 0 records them all.
    u64 launch_limit = 0;

    static Settings FromEnvironment() {
        Settings settings;
        if (const char* value = std::getenv("LANESCOPE_OUT")) {
            settings.out_dir = value;
        }
        if (const char* value = std::getenv("LANESCOPE_PATCHES")) {
            settings.patches = value;
        }
        if (const char* value = std::getenv("LANESCOPE_CAPACITY")) {
            u64 capacity = 0;
            if (ParseCount(value, &capacity) && capacity >= 1 && capacity <= (u64{1} << 26)) {
                settings.capacity = static_cast<u32>(capacity);
            } else {
                Warn("LANESCOPE_CAPACITY needs a count from 1 to 2^26, keeping the default");
            }
        }
        if (const char* value = std::getenv("LANESCOPE_CTAS")) {
            const std::string text = value;
            const size_t colon = text.find(':');
            u64 first = 0;
            u64 count = 0;
            if (colon != std::string::npos && ParseCount(text.substr(0, colon), &first) &&
                ParseCount(text.substr(colon + 1), &count) && count > 0) {
                settings.cta_first = first;
                settings.cta_count = count;
            } else {
                Warn("LANESCOPE_CTAS needs first:count with counts below 2^64, keeping the default");
            }
        }
        if (const char* value = std::getenv("LANESCOPE_KERNEL")) {
            settings.kernel_filter = value;
        }
        if (const char* value = std::getenv("LANESCOPE_LAUNCHES")) {
            u64 limit = 0;
            if (ParseCount(value, &limit)) {
                settings.launch_limit = limit;
            } else {
                Warn("LANESCOPE_LAUNCHES needs a count, recording every launch");
            }
        }
        return settings;
    }

    size_t SlotBytes() const {
        return sizeof(LaunchHeader) + sizeof(Counters) + static_cast<size_t>(capacity) * sizeof(Record);
    }
};

// The pinned host memory of one launch, which holds a copy of its header, its counters, and
// its records, with the device header that points the patches at them. A saved launch gives
// its slot back for reuse, since pinning memory takes far longer than a launch, and each
// launch copies the header with its zero counts to the device again.
struct Slot {
    void* host = nullptr;
    void* device_header = nullptr;
    size_t bytes = 0;

    Counters* counters() const {
        return reinterpret_cast<Counters*>(static_cast<char*>(host) + sizeof(LaunchHeader));
    }
    Record* records() const { return reinterpret_cast<Record*>(counters() + 1); }
};

// One recorded launch whose records wait until it has finished.
struct PendingLaunch {
    u64 index = 0;
    std::string kernel;
    int module_index = -1;
    uint64_t function_pc = 0;
    uint64_t function_size = 0;
    u32 grid[3] = {0, 0, 0};
    u32 block[3] = {0, 0, 0};
    u32 cluster[3] = {0, 0, 0};
    // The JSON members of the architecture, the kernel, and the device.
    std::string facts;
    CUcontext context = nullptr;
    CUdevice device = 0;
    // The stream of the launch, or null once the program has destroyed it.
    Sanitizer_StreamHandle stream = nullptr;
    CUstream driver_stream = nullptr;
    std::thread::id thread;
    Slot slot;
    u64 threads = 0;
};

// The kernel nodes that one thread has launched since the start of its latest graph launch.
struct GraphLaunch {
    int kernel_nodes = 0;
    bool first_admitted = false;
    std::pair<CUcontext, Sanitizer_StreamHandle> first{nullptr, nullptr};
    u64 first_index = 0;
};

// The fate of every launch of the process, which the manifest gives.
struct LaunchCounts {
    u64 seen = 0;
    u64 saved = 0;
    u64 filtered = 0;
    u64 outside_ctas = 0;
    u64 beyond_limit = 0;
    u64 memory_limit = 0;
    u64 allocation_failed = 0;
    u64 without_patches = 0;
    u64 graph_not_recorded = 0;
};

long long NowNanoseconds() {
    timespec now{};
    clock_gettime(CLOCK_REALTIME, &now);
    return static_cast<long long>(now.tv_sec) * 1000000000LL + now.tv_nsec;
}

void FinishRecording();

class Recorder {
public:
    explicit Recorder(Settings settings) : settings_(std::move(settings)) {}

    void OnModuleLoaded(const Sanitizer_ResourceModuleData& data) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!Attach()) {
            return;
        }
        const int index = next_module_++;
        modules_[data.module] = index;
        // A later module may take the handle of an unloaded one.
        patched_modules_.erase(data.module);
        // Every patched instruction slows its kernel, even where nothing records, so a
        // module without a kernel to record keeps its own code.
        if (!settings_.kernel_filter.empty() &&
            !lanescope::NamesFunction(data.pCubin, data.cubinSize, settings_.kernel_filter)) {
            return;
        }
        if (data.pCubin != nullptr && data.cubinSize > 0) {
            WriteFile(Path("module-" + std::to_string(index) + ".cubin"), data.pCubin, data.cubinSize);
        }
        if (PatchModule(data)) {
            patched_modules_.insert(data.module);
        } else {
            ++modules_without_patches_;
        }
    }

    void OnGraphLaunchBegin() {
        std::lock_guard<std::mutex> lock(mutex_);
        graph_launches_[std::this_thread::get_id()] = GraphLaunch{};
    }

    void OnLaunchBegin(const Sanitizer_LaunchData& data, CUcontext queue_context, Sanitizer_StreamHandle queue_stream,
                       bool graph_node) {
        std::unique_lock<std::mutex> lock(mutex_);
        void* header = nullptr;
        if (Attach()) {
            header = graph_node ? AdmitGraphNode(data, queue_context, queue_stream, lock)
                                : Admit(data, queue_context, queue_stream, lock);
        }
        // Every launch gets its own buffer or none, since a launch without one reads whatever
        // pointer the patches of its kernel held before.
        const SanitizerResult result = sanitizerSetLaunchCallbackData(data.hLaunch, data.function, data.hStream, header);
        if (result == SANITIZER_SUCCESS || header == nullptr) {
            return;
        }
        auto& queue = pending_[{queue_context, queue_stream}];
        GiveBack(queue.back());
        queue.pop_back();
        if (graph_node) {
            ++counts_.graph_not_recorded;
        } else {
            Warn("passing the buffer to the patches failed: " + ResultText(result));
        }
    }

    // The synchronization has waited for every launch that its thread queued before it,
    // whatever their exit counts say, since some kernels end CTAs that never run.
    void OnStreamSynchronized(CUcontext context, Sanitizer_StreamHandle stream) {
        std::lock_guard<std::mutex> lock(mutex_);
        SaveSynchronized(context, &stream);
    }

    void OnContextSynchronized(CUcontext context) {
        std::lock_guard<std::mutex> lock(mutex_);
        SaveSynchronized(context, nullptr);
    }

    // An event may stand anywhere in a queue, so its synchronization saves only the launches
    // that have finished. Timing loops end with one, after which a program may exit.
    void OnEventSynchronized(CUcontext context) {
        std::lock_guard<std::mutex> lock(mutex_);
        SaveFinished(context);
    }

    // A blocking copy to the host waits for the work before it on its stream, which this
    // synchronization does first.
    void OnBlockingCopy(CUcontext context, Sanitizer_StreamHandle stream) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto found = pending_.find({context, stream});
            if (found == pending_.end() || found->second.empty()) {
                return;
            }
        }
        if (SanitizerSucceeded(sanitizerStreamSynchronize(stream), "waiting for the launches before a copy")) {
            OnStreamSynchronized(context, stream);
        }
    }

    // A later stream may take the handle of a destroyed one, so the launches of a destroyed
    // stream wait in a list of their own.
    void OnStreamDestroyed(CUcontext context, Sanitizer_StreamHandle stream) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto found = pending_.find({context, stream});
        if (found == pending_.end()) {
            return;
        }
        auto& orphans = orphans_[context];
        for (PendingLaunch& launch : found->second) {
            launch.stream = nullptr;
            launch.driver_stream = nullptr;
            orphans.push_back(std::move(launch));
        }
        pending_.erase(found);
    }

    // A later context may take the address of a destroyed one, and it needs the patches again.
    // The launches that never finish go with their context, whose memory holds their buffers.
    void OnContextDestroyed(CUcontext context) {
        std::unique_lock<std::mutex> lock(mutex_);
        WaitForLaunches(lock, [context](const PendingLaunch& launch) { return launch.context == context; },
                        kLongestWait, true);
        for (auto entry = pending_.begin(); entry != pending_.end();) {
            if (entry->first.first == context) {
                Abandon(entry->second, "context");
                entry = pending_.erase(entry);
            } else {
                ++entry;
            }
        }
        auto orphans = orphans_.find(context);
        if (orphans != orphans_.end()) {
            Abandon(orphans->second, "context");
            orphans_.erase(orphans);
        }
        context_patches_.erase(context);
        auto found = free_slots_.find(context);
        if (found != free_slots_.end()) {
            for (const Slot& slot : found->second) {
                free_bytes_ -= slot.bytes;
                FreeSlot(context, slot);
            }
            free_slots_.erase(found);
        }
    }

    // Saves every launch that has finished, waits a while for the others while their threads
    // still exit, and writes the manifest of the process.
    void OnExit() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (pid_ != getpid()) {
            return;
        }
        WaitForLaunches(lock, [](const PendingLaunch&) { return true; }, kLongestWait, true);
        for (auto& entry : pending_) {
            SaveIdle(entry.second);
            Abandon(entry.second, "exit");
        }
        pending_.clear();
        for (auto& entry : orphans_) {
            Abandon(entry.second, "exit");
        }
        orphans_.clear();
        WriteManifest(true);
        WarnByCause();
    }

private:
    // Takes the process folder at the first CUDA event of the process. A forked child of a
    // process that recorded cannot use CUDA, and it records nothing.
    bool Attach() {
        const pid_t pid = getpid();
        if (pid_ == pid) {
            return true;
        }
        if (pid_ != 0) {
            return false;
        }
        pid_ = pid;
        started_ = NowNanoseconds();
        folder_ = settings_.out_dir + "/process-" + std::to_string(pid);
        if (mkdir(folder_.c_str(), 0777) != 0 && errno != EEXIST) {
            Warn("cannot make the folder " + folder_);
        }
        // The driver registers its exit handlers before this one, which therefore runs first,
        // while the record buffers still exist.
        std::atexit(FinishRecording);
        WriteManifest(false);
        return true;
    }

    bool PatchesLoaded(CUcontext context) {
        auto found = context_patches_.find(context);
        if (found != context_patches_.end()) {
            return found->second;
        }
        const SanitizerResult result = sanitizerAddPatchesFromFile(settings_.patches.c_str(), context);
        if (result != SANITIZER_SUCCESS && patch_error_.empty()) {
            patch_error_ = "loading the patches " + settings_.patches + " failed: " + ResultText(result);
        }
        return context_patches_[context] = result == SANITIZER_SUCCESS;
    }

    // Returns whether every launch of the module counts its exits, which a launch file needs.
    // The patches of a kind of access that the GPU lacks may fail without harm.
    bool PatchModule(const Sanitizer_ResourceModuleData& data) {
        if (!PatchesLoaded(data.context) ||
            !PatchSucceeded(sanitizerPatchInstructions(SANITIZER_INSTRUCTION_BLOCK_EXIT, data.module,
                                                       "LaneScopeBlockExit"))) {
            return false;
        }
        static const std::pair<Sanitizer_InstructionId, const char*> kAccessPatches[] = {
            {SANITIZER_INSTRUCTION_GLOBAL_MEMORY_ACCESS, "LaneScopeGlobalAccess"},
            {SANITIZER_INSTRUCTION_SHARED_MEMORY_ACCESS, "LaneScopeSharedAccess"},
            {SANITIZER_INSTRUCTION_MEMCPY_ASYNC, "LaneScopeMemcpyAsync"},
            {SANITIZER_INSTRUCTION_MATRIX_MEMORY_ACCESS, "LaneScopeMatrixAccess"},
        };
        for (const auto& [instruction, patch] : kAccessPatches) {
            const SanitizerResult result = sanitizerPatchInstructions(instruction, data.module, patch);
            if (result != SANITIZER_SUCCESS && access_patch_warned_.insert(patch).second) {
                Warn(std::string("patching the accesses of ") + patch + " failed: " + ResultText(result));
            }
        }
        return PatchSucceeded(sanitizerPatchModule(data.module));
    }

    bool PatchSucceeded(SanitizerResult result) {
        if (result != SANITIZER_SUCCESS && patch_error_.empty()) {
            patch_error_ = "patching the module failed: " + ResultText(result);
        }
        return result == SANITIZER_SUCCESS;
    }

    // The kernel nodes of one graph launch all take the buffer that the last of them gets, so
    // only a graph with one kernel node can be recorded. The others go without a buffer, which
    // their last node sets for all.
    void* AdmitGraphNode(const Sanitizer_LaunchData& data, CUcontext queue_context, Sanitizer_StreamHandle queue_stream,
                         std::unique_lock<std::mutex>& lock) {
        GraphLaunch& graph = graph_launches_[std::this_thread::get_id()];
        if (++graph.kernel_nodes == 1) {
            void* header = Admit(data, queue_context, queue_stream, lock);
            if (header != nullptr) {
                graph.first = {queue_context, queue_stream};
                graph.first_index = next_launch_ - 1;
                graph.first_admitted = true;
            }
            return header;
        }
        if (graph.first_admitted) {
            graph.first_admitted = false;
            auto& queue = pending_[graph.first];
            const u64 index = graph.first_index;
            auto first = std::find_if(queue.begin(), queue.end(),
                                      [index](const PendingLaunch& launch) { return launch.index == index; });
            if (first != queue.end()) {
                GiveBack(*first);
                queue.erase(first);
                ++counts_.graph_not_recorded;
            }
        }
        const std::string kernel = data.functionName ? data.functionName : "";
        ++counts_.seen;
        ++(FilterMatches(kernel) ? counts_.graph_not_recorded : counts_.filtered);
        return nullptr;
    }

    bool FilterMatches(const std::string& kernel) {
        if (settings_.kernel_filter.empty()) {
            return true;
        }
        auto found = filter_matches_.find(kernel);
        if (found == filter_matches_.end()) {
            found = filter_matches_.emplace(kernel, lanescope::NameHolds(kernel, settings_.kernel_filter)).first;
        }
        return found->second;
    }

    // Queues a launch for the record and returns its device header, or returns null and counts
    // why the launch goes without a buffer.
    void* Admit(const Sanitizer_LaunchData& data, CUcontext queue_context, Sanitizer_StreamHandle queue_stream,
                std::unique_lock<std::mutex>& lock) {
        const std::string kernel = data.functionName ? data.functionName : "";
        ++counts_.seen;
        if (kernel_names_.size() < kListedKernels) {
            kernel_names_.insert(kernel);
        }
        if (!FilterMatches(kernel)) {
            ++counts_.filtered;
            return nullptr;
        }
        if (patched_modules_.count(data.module) == 0) {
            ++counts_.without_patches;
            unpatched_arch_ = lanescope::ArchName(data.device);
            return nullptr;
        }
        const u64 ctas = static_cast<u64>(data.gridDim_x) * data.gridDim_y * data.gridDim_z;
        if (settings_.cta_first >= ctas) {
            ++counts_.outside_ctas;
            return nullptr;
        }
        if (settings_.launch_limit > 0 && ++kernel_launches_[kernel] > settings_.launch_limit) {
            ++counts_.beyond_limit;
            return nullptr;
        }
        SaveFinished(data.context);
        const size_t bytes = settings_.SlotBytes();
        if (!WaitForRoom(data.device, bytes, lock)) {
            ++counts_.memory_limit;
            return nullptr;
        }
        const Slot slot = TakeSlot(data.context, bytes);
        if (slot.host == nullptr) {
            ++counts_.allocation_failed;
            return nullptr;
        }
        // The copy runs before the launch on its stream, and the pinned source never changes.
        if (!SanitizerSucceeded(sanitizerMemcpyHostToDeviceAsync(slot.device_header, slot.host, sizeof(LaunchHeader),
                                                                 data.hStream),
                                "copying the buffer header")) {
            KeepSlot(data.context, slot);
            return nullptr;
        }
        PendingLaunch launch;
        launch.index = next_launch_++;
        launch.kernel = kernel;
        launch.module_index = modules_.count(data.module) ? modules_[data.module] : -1;
        SanitizerSucceeded(sanitizerGetFunctionPcAndSize(data.module, data.functionName, &launch.function_pc,
                                                         &launch.function_size),
                           "finding the start PC of " + kernel);
        launch.grid[0] = data.gridDim_x;
        launch.grid[1] = data.gridDim_y;
        launch.grid[2] = data.gridDim_z;
        launch.block[0] = data.blockDim_x;
        launch.block[1] = data.blockDim_y;
        launch.block[2] = data.blockDim_z;
        launch.cluster[0] = data.clusterDim_x;
        launch.cluster[1] = data.clusterDim_y;
        launch.cluster[2] = data.clusterDim_z;
        launch.facts = ", \"cluster\": " + JsonTriple(launch.cluster) +
                       lanescope::FunctionFactsJson(data.function) + DeviceFacts(data.device);
        launch.context = data.context;
        launch.device = data.device;
        launch.stream = data.hStream;
        launch.driver_stream = data.stream;
        launch.thread = std::this_thread::get_id();
        launch.slot = slot;
        launch.threads = ctas * data.blockDim_x * data.blockDim_y * data.blockDim_z;
        pending_bytes_[data.device] += bytes;
        pending_[{queue_context, queue_stream}].push_back(std::move(launch));
        return slot.device_header;
    }

    // Returns the JSON members of the architecture and the limits of a device.
    const std::string& DeviceFacts(CUdevice device) {
        auto found = device_facts_.find(device);
        if (found == device_facts_.end()) {
            const std::string facts = ", \"arch\": \"" + lanescope::ArchName(device) +
                                      "\", \"device\": " + lanescope::DeviceLimitsJson(device);
            found = device_facts_.emplace(device, facts).first;
        }
        return found->second;
    }

    static size_t PinnedLimit(CUdevice device) {
        size_t limit = kPinnedBytes;
        for (const size_t memory : {lanescope::DeviceMemory(device), lanescope::HostMemory()}) {
            if (memory > 0) {
                limit = std::min(limit, memory / 4);
            }
        }
        return limit;
    }

    // Unfinished launches hold their buffers. Past the pinned limit, a new launch waits a while
    // for older ones to finish, since a program that queues launches far ahead of the GPU
    // would otherwise go unrecorded.
    bool WaitForRoom(CUdevice device, size_t bytes, std::unique_lock<std::mutex>& lock) {
        const size_t limit = PinnedLimit(device);
        const auto full = [&] {
            const size_t pending = pending_bytes_[device];
            return pending > 0 && pending + bytes > limit;
        };
        if (!full()) {
            return true;
        }
        // Once a wait has stalled, later launches wait only after some thread exits again.
        if (stalled_exits_.count(device) && stalled_exits_[device] == ExitedOn(device)) {
            return false;
        }
        WaitForLaunches(lock, [device](const PendingLaunch& launch) { return launch.device == device; }, kRoomWait,
                        false, [&] { return !full(); });
        if (full()) {
            stalled_exits_[device] = ExitedOn(device);
            return false;
        }
        stalled_exits_.erase(device);
        return true;
    }

    u64 ExitedOn(CUdevice device) const {
        u64 exited = 0;
        ForEachPending([&](const PendingLaunch& launch) {
            if (launch.device == device) {
                exited += ExitedThreads(launch);
            }
        });
        return exited;
    }

    template <typename Visit>
    void ForEachPending(Visit visit) const {
        for (const auto& entry : pending_) {
            for (const PendingLaunch& launch : entry.second) {
                visit(launch);
            }
        }
        for (const auto& entry : orphans_) {
            for (const PendingLaunch& launch : entry.second) {
                visit(launch);
            }
        }
    }

    // Saves the selected launches as they finish, until none is left, `enough` holds, the time
    // runs out, or, with `stall`, their threads stop exiting. The lock opens between polls for
    // the callbacks of other threads.
    template <typename Select, typename Enough = bool (*)()>
    void WaitForLaunches(std::unique_lock<std::mutex>& lock, Select select, std::chrono::seconds longest, bool stall,
                         Enough enough = [] { return false; }) {
        const auto start = std::chrono::steady_clock::now();
        auto moved = start;
        u64 last = ~u64{0};
        while (true) {
            u64 exited = 0;
            bool waiting = false;
            for (auto& entry : pending_) {
                SaveFinishedOf(entry.second);
            }
            for (auto& entry : orphans_) {
                SaveFinishedOf(entry.second);
            }
            ForEachPending([&](const PendingLaunch& launch) {
                if (select(launch)) {
                    waiting = true;
                    exited += ExitedThreads(launch);
                }
            });
            const auto now = std::chrono::steady_clock::now();
            if (exited != last) {
                last = exited;
                moved = now;
            }
            if (!waiting || enough() || (stall && now - moved > kStallTime) || now - start > longest) {
                return;
            }
            lock.unlock();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            lock.lock();
        }
    }

    // Records the launches that never finished, which give their buffers up with them.
    void Abandon(std::deque<PendingLaunch>& launches, const char* cause) {
        for (const PendingLaunch& launch : launches) {
            pending_bytes_[launch.device] -= launch.slot.bytes;
            unfinished_.push_back("{\"kernel\": " + JsonText(launch.kernel) +
                                  ", \"exited\": " + std::to_string(ExitedThreads(launch)) +
                                  ", \"threads\": " + std::to_string(launch.threads) + ", \"cause\": \"" + cause +
                                  "\"}");
            if (cause == std::string("exit")) {
                ++unfinished_at_exit_;
            } else {
                ++unfinished_at_context_end_;
            }
        }
        launches.clear();
    }

    std::string Path(const std::string& name) const { return folder_ + "/" + name; }

    // A file appears under its name only when complete, so a crash leaves no half of one.
    static void WriteFile(const std::string& path, const void* data, size_t bytes) {
        const std::string staged = path + ".part";
        FILE* file = std::fopen(staged.c_str(), "wb");
        if (file == nullptr) {
            Warn("cannot write " + staged);
            return;
        }
        const bool written = bytes == 0 || std::fwrite(data, 1, bytes, file) == bytes;
        if (std::fclose(file) != 0 || !written || std::rename(staged.c_str(), path.c_str()) != 0) {
            Warn("cannot write " + path);
            std::remove(staged.c_str());
        }
    }

    static u64 ExitedThreads(const PendingLaunch& launch) {
        return __atomic_load_n(&launch.slot.counters()->exited, __ATOMIC_ACQUIRE);
    }

    // The last warp of a launch gives the host its count of records before every exit, so a
    // launch whose every thread has exited holds its complete records.
    static bool Finished(const PendingLaunch& launch) { return ExitedThreads(launch) >= launch.threads; }

    // A launch that has run but never gave its counts, such as one whose CTAs end the grid
    // early, has them in its device header. Its stream is idle, which makes the copy prompt.
    static void ReadDeviceCounts(PendingLaunch& launch) {
        if (Finished(launch)) {
            return;
        }
        LaunchHeader header;
        if (SanitizerSucceeded(sanitizerMemcpyDeviceToHost(&header, launch.slot.device_header, sizeof(header),
                                                           launch.stream),
                               "reading the counts of a launch")) {
            launch.slot.counters()->count = header.taken;
            __atomic_store_n(&launch.slot.counters()->exited, header.exits, __ATOMIC_RELEASE);
        }
    }

    // At exit, a launch on a stream with no work left has run, whatever its exit count says.
    void SaveIdle(std::deque<PendingLaunch>& launches) {
        using QueryStream = CUresult (*)(CUstream);
        static const auto query = reinterpret_cast<QueryStream>(lanescope::DriverSymbol("cuStreamQuery"));
        for (auto launch = launches.begin(); launch != launches.end();) {
            if (query != nullptr && launch->stream != nullptr && query(launch->driver_stream) == CUDA_SUCCESS) {
                ReadDeviceCounts(*launch);
                SaveLaunchFiles(*launch);
                launch = launches.erase(launch);
            } else {
                ++launch;
            }
        }
    }

    void SaveFinishedOf(std::deque<PendingLaunch>& launches) {
        for (auto launch = launches.begin(); launch != launches.end();) {
            if (Finished(*launch)) {
                SaveLaunchFiles(*launch);
                launch = launches.erase(launch);
            } else {
                ++launch;
            }
        }
    }

    void SaveFinished(CUcontext context) {
        for (auto entry = pending_.begin(); entry != pending_.end();) {
            if (entry->first.first == context) {
                SaveFinishedOf(entry->second);
            }
            entry = entry->second.empty() ? pending_.erase(entry) : std::next(entry);
        }
        auto found = orphans_.find(context);
        if (found != orphans_.end()) {
            SaveFinishedOf(found->second);
            if (found->second.empty()) {
                orphans_.erase(found);
            }
        }
    }

    // A launch that another thread queued may have come after the start of the synchronization,
    // and it counts only once finished.
    void SaveSynchronized(CUcontext context, const Sanitizer_StreamHandle* stream) {
        const std::thread::id thread = std::this_thread::get_id();
        const auto save = [&](std::deque<PendingLaunch>& launches) {
            for (auto launch = launches.begin(); launch != launches.end();) {
                if (launch->thread == thread || Finished(*launch)) {
                    ReadDeviceCounts(*launch);
                    SaveLaunchFiles(*launch);
                    launch = launches.erase(launch);
                } else {
                    ++launch;
                }
            }
        };
        for (auto& entry : pending_) {
            if (entry.first.first == context && (stream == nullptr || entry.first.second == *stream)) {
                save(entry.second);
            }
        }
        auto orphans = orphans_.find(context);
        if (stream == nullptr && orphans != orphans_.end()) {
            save(orphans->second);
        }
        SaveFinished(context);
    }

    Slot TakeSlot(CUcontext context, size_t bytes) {
        auto& kept = free_slots_[context];
        if (!kept.empty()) {
            const Slot slot = kept.back();
            kept.pop_back();
            free_bytes_ -= slot.bytes;
            return slot;
        }
        // One failed allocation stops the others, since each would fail and warn as well.
        if (!allocation_error_.empty()) {
            return Slot{};
        }
        Slot slot;
        slot.bytes = bytes;
        SanitizerResult result = sanitizerAllocHost(context, &slot.host, bytes);
        if (result != SANITIZER_SUCCESS) {
            allocation_error_ = ResultText(result);
            return Slot{};
        }
        result = sanitizerAlloc(context, &slot.device_header, sizeof(LaunchHeader));
        if (result != SANITIZER_SUCCESS) {
            allocation_error_ = ResultText(result);
            sanitizerFreeHost(context, slot.host);
            return Slot{};
        }
        std::memset(slot.host, 0, bytes);
        auto* header = static_cast<LaunchHeader*>(slot.host);
        *header = LaunchHeader{settings_.cta_first, settings_.cta_count, slot.counters(), slot.records(), 0, 0,
                               settings_.capacity, 0};
        return slot;
    }

    static void FreeSlot(CUcontext context, const Slot& slot) {
        SanitizerSucceeded(sanitizerFreeHost(context, slot.host), "freeing the record buffer");
        SanitizerSucceeded(sanitizerFree(context, slot.device_header), "freeing the buffer header");
    }

    // Every buffer of a recording has the same size, so a kept one serves any later launch.
    void GiveBack(const PendingLaunch& launch) {
        pending_bytes_[launch.device] -= launch.slot.bytes;
        if (free_bytes_ + pending_bytes_[launch.device] + launch.slot.bytes <= PinnedLimit(launch.device)) {
            KeepSlot(launch.context, launch.slot);
        } else {
            FreeSlot(launch.context, launch.slot);
        }
    }

    void KeepSlot(CUcontext context, const Slot& slot) {
        free_slots_[context].push_back(slot);
        free_bytes_ += slot.bytes;
    }

    // The launch has finished, so its counters and records in pinned host memory are
    // complete and need no copy.
    void SaveLaunchFiles(PendingLaunch& launch) {
        Counters* counters = launch.slot.counters();
        const u64 attempts = counters->count;
        const u64 count = std::min<u64>(attempts, settings_.capacity);
        const std::string stem = "launch-" + std::to_string(launch.index);
        WriteFile(Path(stem + ".bin"), launch.slot.records(), count * sizeof(Record));
        const std::string json =
            "{\"format\": " + std::to_string(kFormatVersion) + ", \"pid\": " + std::to_string(pid_) +
            ", \"kernel\": " + JsonText(launch.kernel) + ", \"launch\": " + std::to_string(launch.index) +
            ", \"module\": " + std::to_string(launch.module_index) +
            ", \"function_pc\": " + std::to_string(launch.function_pc) +
            ", \"function_size\": " + std::to_string(launch.function_size) + ", \"grid\": " + JsonTriple(launch.grid) +
            ", \"block\": " + JsonTriple(launch.block) + launch.facts + ", \"records\": " + std::to_string(count) +
            ", \"dropped\": " + std::to_string(attempts - count) +
            ", \"capacity\": " + std::to_string(settings_.capacity) +
            ", \"cta_first\": " + std::to_string(settings_.cta_first) +
            ", \"cta_count\": " + std::to_string(settings_.cta_count) +
            ", \"exited\": " + std::to_string(ExitedThreads(launch)) +
            ", \"threads\": " + std::to_string(launch.threads) +
            ", \"record_bytes\": " + std::to_string(sizeof(Record)) + "}\n";
        WriteFile(Path(stem + ".json"), json.data(), json.size());
        ++counts_.saved;
        // The next launch of the slot reads zeros wherever its warps write nothing.
        std::memset(counters, 0, sizeof(Counters) + count * sizeof(Record));
        GiveBack(launch);
    }

    void WriteManifest(bool ended) {
        std::string unfinished;
        for (const std::string& launch : unfinished_) {
            unfinished += (unfinished.empty() ? "" : ", ") + launch;
        }
        std::string kernels;
        for (const std::string& name : kernel_names_) {
            kernels += (kernels.empty() ? "" : ", ") + JsonText(name);
        }
        const std::string json =
            "{\"format\": " + std::to_string(kFormatVersion) + ", \"pid\": " + std::to_string(pid_) +
            ", \"started\": " + std::to_string(started_) + ", \"ended\": " + (ended ? "true" : "false") +
            ", \"kernel\": " + JsonText(settings_.kernel_filter) + ", \"ctas\": [" +
            std::to_string(settings_.cta_first) + ", " + std::to_string(settings_.cta_count) + "]" +
            ", \"capacity\": " + std::to_string(settings_.capacity) +
            ", \"launch_limit\": " + std::to_string(settings_.launch_limit) +
            ", \"seen\": " + std::to_string(counts_.seen) + ", \"saved\": " + std::to_string(counts_.saved) +
            ", \"filtered\": " + std::to_string(counts_.filtered) +
            ", \"outside_ctas\": " + std::to_string(counts_.outside_ctas) +
            ", \"beyond_limit\": " + std::to_string(counts_.beyond_limit) +
            ", \"memory_limit\": " + std::to_string(counts_.memory_limit) +
            ", \"allocation_failed\": " + std::to_string(counts_.allocation_failed) +
            ", \"without_patches\": " + std::to_string(counts_.without_patches) +
            ", \"modules_without_patches\": " + std::to_string(modules_without_patches_) +
            ", \"graph_not_recorded\": " + std::to_string(counts_.graph_not_recorded) +
            ", \"unfinished\": [" + unfinished + "], \"kernels\": [" + kernels + "]}\n";
        WriteFile(Path("process.json"), json.data(), json.size());
    }

    void WarnByCause() const {
        const auto launches = [](u64 count) { return count == 1 ? std::string("1 launch has") : std::to_string(count) + " launches have"; };
        if (unfinished_at_exit_ > 0) {
            Warn(launches(unfinished_at_exit_) +
                 " no launch files, since they had not finished when the program exited, with " +
                 UnfinishedExample("exit") +
                 ". A cudaDeviceSynchronize or a copy of the result before the end of the program records them");
        }
        if (unfinished_at_context_end_ > 0) {
            Warn(launches(unfinished_at_context_end_) +
                 " no launch files, since their context was destroyed before they finished, with " +
                 UnfinishedExample("context"));
        }
        if (counts_.memory_limit > 0) {
            Warn(launches(counts_.memory_limit) +
                 " no launch files, since the unfinished launches before them held the pinned memory of the "
                 "recorder (" + std::to_string(PinnedLimit(0) >> 20) +
                 " MB at most) for 10 s. A smaller --capacity records more of them");
        }
        if (counts_.allocation_failed > 0) {
            Warn(launches(counts_.allocation_failed) + " no launch files, since allocating a record buffer of " +
                 std::to_string(settings_.SlotBytes()) + " bytes failed (" + allocation_error_ +
                 "). A smaller --capacity needs less memory");
        }
        if (counts_.without_patches > 0) {
            Warn(launches(counts_.without_patches) + " no launch files, since the recorder could not patch " +
                 std::to_string(modules_without_patches_) + " of their modules: " + patch_error_ +
                 ". The GPU is " + unpatched_arch_ + ", and lanescope record without --arch builds the patches "
                 "for it");
        }
        if (counts_.graph_not_recorded > 0) {
            Warn(launches(counts_.graph_not_recorded) +
                 " no launch files, since they ran in CUDA graphs with more than one kernel, which the recorder "
                 "cannot tell apart. It records graphs of one kernel and kernels launched outside graphs");
        }
    }

    std::string UnfinishedExample(const char* cause) const {
        const std::string tag = std::string("\"cause\": \"") + cause + "\"";
        for (const std::string& launch : unfinished_) {
            if (launch.find(tag) != std::string::npos) {
                return "these exit counts of the first: " + launch;
            }
        }
        return "no details";
    }

    Settings settings_;
    std::mutex mutex_;
    pid_t pid_ = 0;
    long long started_ = 0;
    std::string folder_;
    std::map<CUcontext, bool> context_patches_;
    std::map<CUmodule, int> modules_;
    std::set<CUmodule> patched_modules_;
    std::set<std::string> access_patch_warned_;
    std::string patch_error_;
    std::string unpatched_arch_;
    int modules_without_patches_ = 0;
    std::map<std::pair<CUcontext, Sanitizer_StreamHandle>, std::deque<PendingLaunch>> pending_;
    std::map<CUcontext, std::deque<PendingLaunch>> orphans_;
    std::map<CUcontext, std::vector<Slot>> free_slots_;
    size_t free_bytes_ = 0;
    std::map<CUdevice, size_t> pending_bytes_;
    std::map<CUdevice, u64> stalled_exits_;
    std::map<CUdevice, std::string> device_facts_;
    std::map<std::string, bool> filter_matches_;
    std::map<std::thread::id, GraphLaunch> graph_launches_;
    std::map<std::string, u64> kernel_launches_;
    std::set<std::string> kernel_names_;
    std::string allocation_error_;
    std::vector<std::string> unfinished_;
    u64 unfinished_at_exit_ = 0;
    u64 unfinished_at_context_end_ = 0;
    LaunchCounts counts_;
    int next_module_ = 0;
    u64 next_launch_ = 0;
};

Recorder* active_recorder = nullptr;

void FinishRecording() {
    if (active_recorder != nullptr) {
        active_recorder->OnExit();
    }
}

void OnSanitizerEvent(void* userdata, Sanitizer_CallbackDomain domain, Sanitizer_CallbackId cbid,
                      const void* cbdata) {
    auto* recorder = static_cast<Recorder*>(userdata);
    if (domain == SANITIZER_CB_DOMAIN_RESOURCE && cbid == SANITIZER_CBID_RESOURCE_MODULE_LOADED) {
        recorder->OnModuleLoaded(*static_cast<const Sanitizer_ResourceModuleData*>(cbdata));
    } else if (domain == SANITIZER_CB_DOMAIN_RESOURCE && cbid == SANITIZER_CBID_RESOURCE_STREAM_DESTROY_STARTING) {
        const auto& data = *static_cast<const Sanitizer_ResourceStreamData*>(cbdata);
        recorder->OnStreamDestroyed(data.context, data.hStream);
    } else if (domain == SANITIZER_CB_DOMAIN_RESOURCE && cbid == SANITIZER_CBID_RESOURCE_CONTEXT_DESTROY_STARTING) {
        recorder->OnContextDestroyed(static_cast<const Sanitizer_ResourceContextData*>(cbdata)->context);
    } else if (domain == SANITIZER_CB_DOMAIN_LAUNCH && cbid == SANITIZER_CBID_LAUNCH_BEGIN) {
        const auto& data = *static_cast<const Sanitizer_LaunchData*>(cbdata);
        recorder->OnLaunchBegin(data, data.context, data.hStream, false);
    } else if (domain == SANITIZER_CB_DOMAIN_GRAPHS && cbid == SANITIZER_CBID_GRAPHS_LAUNCH_BEGIN) {
        if (!static_cast<const Sanitizer_GraphLaunchData*>(cbdata)->isGraphUpload) {
            recorder->OnGraphLaunchBegin();
        }
    } else if (domain == SANITIZER_CB_DOMAIN_GRAPHS && cbid == SANITIZER_CBID_GRAPHS_NODE_LAUNCH_BEGIN) {
        const auto& node = *static_cast<const Sanitizer_GraphNodeLaunchData*>(cbdata);
        // A sync of the stream that launched the graph waits for its kernels.
        if (node.nodeType == CU_GRAPH_NODE_TYPE_KERNEL && !node.isGraphUpload) {
            recorder->OnLaunchBegin(node.launchData, node.launchData.apiContext, node.launchData.hApiStream, true);
        }
    } else if (domain == SANITIZER_CB_DOMAIN_MEMCPY && cbid == SANITIZER_CBID_MEMCPY_STARTING) {
        const auto& data = *static_cast<const Sanitizer_MemcpyData*>(cbdata);
        if (!data.isAsync && data.direction == SANITIZER_MEMCPY_DIRECTION_DEVICE_TO_HOST) {
            recorder->OnBlockingCopy(data.apiContext, data.hApiStream);
        }
    } else if (domain == SANITIZER_CB_DOMAIN_SYNCHRONIZE) {
        const auto& data = *static_cast<const Sanitizer_SynchronizeData*>(cbdata);
        if (cbid == SANITIZER_CBID_SYNCHRONIZE_STREAM_SYNCHRONIZED) {
            recorder->OnStreamSynchronized(data.context, data.hStream);
        } else if (cbid == SANITIZER_CBID_SYNCHRONIZE_CONTEXT_SYNCHRONIZED) {
            recorder->OnContextSynchronized(data.context);
        }
    } else if (domain == SANITIZER_CB_DOMAIN_EVENTS && cbid == SANITIZER_CBID_EVENTS_SYNCHRONIZE) {
        recorder->OnEventSynchronized(static_cast<const Sanitizer_EventData*>(cbdata)->context);
    }
}

int StartRecording() {
    Settings settings = Settings::FromEnvironment();
    if (settings.out_dir.empty() || settings.patches.empty()) {
        Warn("set LANESCOPE_OUT and LANESCOPE_PATCHES to record");
        return 1;
    }
    // The recorder lives as long as the process, so it is never freed.
    auto* recorder = new Recorder(std::move(settings));
    active_recorder = recorder;
    Sanitizer_SubscriberHandle handle;
    if (!SanitizerSucceeded(sanitizerSubscribe(&handle, OnSanitizerEvent, recorder), "subscribing to callbacks")) {
        return 1;
    }
    static const std::pair<Sanitizer_CallbackDomain, const char*> kDomains[] = {
        {SANITIZER_CB_DOMAIN_RESOURCE, "resource"}, {SANITIZER_CB_DOMAIN_LAUNCH, "launch"},
        {SANITIZER_CB_DOMAIN_SYNCHRONIZE, "synchronize"}, {SANITIZER_CB_DOMAIN_MEMCPY, "copy"},
        {SANITIZER_CB_DOMAIN_GRAPHS, "graph"},
    };
    for (const auto& [domain, name] : kDomains) {
        SanitizerSucceeded(sanitizerEnableDomain(1, handle, domain), std::string("enabling ") + name + " callbacks");
    }
    SanitizerSucceeded(sanitizerEnableCallback(1, handle, SANITIZER_CB_DOMAIN_EVENTS, SANITIZER_CBID_EVENTS_SYNCHRONIZE),
                       "enabling event synchronize callbacks");
    return 0;
}

// LD_PRELOAD runs this initializer before main, as in the MemoryTracker sample of NVIDIA.
[[maybe_unused]] const int started = StartRecording();

}  // namespace
