#include "cubin.h"
#include "launch_facts.h"
#include "record.h"

#include <pthread.h>
#include <sanitizer.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using lanescope::Counters;
using lanescope::GraphNode;
using lanescope::GraphTable;
using lanescope::LaunchHeader;
using lanescope::Record;
using lanescope::RecordPool;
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
// The most records of one launch, which the size of a record keeps far below the counts of u32.
constexpr u64 kMostRecords = u64{1} << 26;
// The import of a launch takes up to this many times the memory of its records. A buffer larger
// than the first size therefore takes at most this part of the memory that is available.
constexpr size_t kImportCopies = 5;
// Once a launch of a kernel had room for every access, further ones take larger buffers only
// within this part of the bytes that all of them may write, which keeps a long run fast.
constexpr u64 kRepeatPart = 8;
// The fewest records of one segment of the buffer that the kernels of a graph launch share.
constexpr u32 kLeastSegment = 1u << 14;
// The room, in segments, that a stream of a graph launch needs to take one more of them.
constexpr size_t kSparedSegments = 4;
// The most kernels that one graph launch records on one stream, which keeps its table half empty.
constexpr size_t kMostGraphKernels = lanescope::kGraphNodes / 2;
// The manifest names at most this many of the kernels that the program launched.
constexpr size_t kListedKernels = 100;
// Without a launch limit, a process that has saved this many launches gets a warning.
constexpr u64 kManyLaunches = 10000;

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
    // The most records that a launch after an overflow may get.
    u64 largest_capacity = 0;
    // The most bytes of records that the launches with a buffer past the first size may write.
    u64 larger_bytes = 0;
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
            if (ParseCount(value, &capacity) && capacity >= 1 && capacity <= kMostRecords) {
                settings.capacity = static_cast<u32>(capacity);
            } else {
                Warn("LANESCOPE_CAPACITY needs a count from 1 to 2^26, keeping the default");
            }
        }
        if (const char* value = std::getenv("LANESCOPE_LARGEST_CAPACITY")) {
            if (ParseCount(value, &settings.largest_capacity)) {
                settings.largest_capacity = std::min(settings.largest_capacity, kMostRecords);
            } else {
                Warn("LANESCOPE_LARGEST_CAPACITY needs a count, keeping every buffer at its first size");
            }
        }
        if (const char* value = std::getenv("LANESCOPE_LARGER_BYTES")) {
            if (!ParseCount(value, &settings.larger_bytes)) {
                Warn("LANESCOPE_LARGER_BYTES needs a count, keeping every buffer at its first size");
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
};

size_t SlotBytes(u32 capacity) {
    return sizeof(LaunchHeader) + sizeof(Counters) + static_cast<size_t>(capacity) * sizeof(Record);
}

// The pinned host memory of one launch, which holds a copy of its header, its counters, and
// its records, with the device header that points the patches at them. A saved launch gives
// its slot back for reuse, since pinning memory takes far longer than a launch, and each
// launch copies the header with its zero counts to the device again.
struct Slot {
    void* host = nullptr;
    void* device_header = nullptr;
    u32 capacity = 0;
    size_t bytes = 0;

    Counters* counters() const {
        return reinterpret_cast<Counters*>(static_cast<char*>(host) + sizeof(LaunchHeader));
    }
    Record* records() const { return reinterpret_cast<Record*>(counters() + 1); }
};

// The table and the records that the kernels of one graph launch on one stream share.
struct GraphBuffer {
    struct Node {
        u32 place = 0;
        u32 capacity = 0;
        u64 threads = 0;
    };

    CUcontext context = nullptr;
    CUdevice device = 0;
    size_t pinned_limit = 0;
    // The host and the device copy of the table.
    Slot table;
    bool on_device = false;
    std::vector<Slot> segments;
    std::vector<Node> nodes;
    // The records that the nodes may take together.
    u64 wanted = 0;
    // Set until the graph launch has given its last node.
    bool open = true;
    // Set where a conditional node runs others any number of times, which their exits alone
    // cannot tell before a synchronization.
    bool runs_vary = false;
    // The first nodes, which have finished.
    mutable size_t finished = 0;
    // The launches of the nodes that wait for their files, and those that have them.
    size_t unsaved = 0;
    size_t written = 0;
    // The records in use, and those of each node by its place, known once the launch is saved.
    u64 used = 0;
    bool split = false;
    std::map<u32, std::vector<u32>> node_records;

    GraphTable* host() const { return static_cast<GraphTable*>(table.host); }
    GraphTable* on_gpu() const { return static_cast<GraphTable*>(table.device_header); }
    u64 capacity() const { return static_cast<u64>(host()->pool.segments) * host()->pool.segment_records; }
    size_t bytes() const {
        size_t total = table.bytes;
        for (const Slot& segment : segments) {
            total += segment.bytes;
        }
        return total;
    }
    bool Finished() const {
        while (finished < nodes.size() &&
               __atomic_load_n(&host()->nodes[nodes[finished].place].counters.exited, __ATOMIC_ACQUIRE) >=
                   nodes[finished].threads) {
            ++finished;
        }
        return !open && !runs_vary && finished == nodes.size();
    }
};

// The module, the kernel, the grid, and the block that launches with alike accesses share.
using LaunchShape = std::tuple<CUmodule, std::string, std::array<u32, 6>>;

// The most accesses that a launch past its buffer made, and whether a later launch of its shape
// has a buffer for as many.
struct Overflow {
    u64 accesses = 0;
    bool made_up = false;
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
    CUmodule module = nullptr;
    CUdevice device = 0;
    // The context and stream whose synchronization waits for the launch.
    std::pair<CUcontext, Sanitizer_StreamHandle> queue{nullptr, nullptr};
    // Set once the program has destroyed the stream, whose handle a later stream may take.
    bool orphan = false;
    // Set while one thread saves the launch, which keeps every other thread away from it.
    bool claimed = false;
    // The stream of the launch, or null once the program has destroyed it.
    Sanitizer_StreamHandle stream = nullptr;
    CUstream driver_stream = nullptr;
    std::thread::id thread;
    // The slot of the launch, or for a kernel of a graph its part of the table, without bytes.
    Slot slot;
    std::shared_ptr<GraphBuffer> graph;
    u32 graph_place = 0;
    size_t pinned_limit = 0;
    u64 threads = 0;
    // Set where the files of the launch hold it alone, known once it is saved.
    bool recorded = false;
    // Set where the other kernels of a graph launch took the records that this one lacks.
    bool crowded_out = false;
    // The accesses that the launch made, known once its files are written.
    u64 accesses = 0;

    LaunchShape Shape() const {
        return {module, kernel, {grid[0], grid[1], grid[2], block[0], block[1], block[2]}};
    }
};

// The graph launch that one thread is in, with a buffer for each stream that its nodes run on.
struct GraphLaunch {
    bool runs_vary = false;
    std::map<Sanitizer_StreamHandle, std::shared_ptr<GraphBuffer>> buffers;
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
    // The saved launches that lack accesses for want of room in the buffer of their graph.
    u64 graph_crowded_out = 0;
};

long long NowNanoseconds() {
    timespec now{};
    clock_gettime(CLOCK_REALTIME, &now);
    return static_cast<long long>(now.tv_sec) * 1000000000LL + now.tv_nsec;
}

// Return the module of a function, or null where the driver does not know it.
CUmodule FunctionModule(CUfunction function) {
    using GetModule = CUresult (*)(CUmodule*, CUfunction);
    static const auto get = reinterpret_cast<GetModule>(lanescope::DriverSymbol("cuFuncGetModule"));
    CUmodule module = nullptr;
    return get != nullptr && get(&module, function) == CUDA_SUCCESS ? module : nullptr;
}

void FinishRecording();

// Set while a thread runs recorder code. A CUDA or Sanitizer call of the recorder may raise a
// callback on the same thread, such as the synchronization that cuStreamQuery reports, and the
// recorder drops such a callback, since it concerns no work of the program.
thread_local bool in_recorder = false;

class RecorderScope {
public:
    RecorderScope() { in_recorder = true; }
    ~RecorderScope() { in_recorder = false; }
    RecorderScope(const RecorderScope&) = delete;
    RecorderScope& operator=(const RecorderScope&) = delete;
};

// The pointer that the patches of one launch get, and the number of its launch file where it
// records.
struct Admission {
    void* data = nullptr;
    bool admitted = false;
    u64 index = 0;
};

// The launch call that this thread is in, with its module where the launch may record. The module
// stays null for a function that the driver names no module for.
struct LaunchCall {
    CUfunction function = nullptr;
    CUmodule module = nullptr;
    bool may_record = false;
};
thread_local LaunchCall launch_call;

// A slot that the lock holder gave up, which the recorder frees once it has released the lock.
using FreedSlots = std::vector<std::pair<CUcontext, Slot>>;

// The launches before an event record of one thread on one stream.
struct EventMark {
    std::pair<CUcontext, Sanitizer_StreamHandle> queue{nullptr, nullptr};
    std::thread::id thread;
    u64 next_launch = 0;
};

// The recorder keeps its state under mutex_ and makes no CUDA or Sanitizer call and writes no
// launch file while it holds that lock. A thread takes what it has to do under the lock, marks
// the launches it saves as claimed, which keeps every other thread away from them, does the
// work without the lock, and takes the lock again to update the state.
class Recorder {
public:
    explicit Recorder(Settings settings) : settings_(std::move(settings)) {}

    bool Active() const { return active_.load(std::memory_order_acquire); }

    // A child forked while another thread held a lock would wait on it forever, and the fork
    // therefore waits until no thread holds one. The module patches take patch_mutex_ only after the
    // process has attached, and a child of an attached process records nothing.
    void BeforeFork() {
        attach_mutex_.lock();
        mutex_.lock();
    }

    void AfterForkInParent() {
        mutex_.unlock();
        attach_mutex_.unlock();
    }

    // CUDA cannot run in the child of a process that has used it, and such a child records
    // nothing. A child of a process that has not used CUDA yet records into a folder of its own.
    void AfterForkInChild() {
        mutex_.unlock();
        attach_mutex_.unlock();
        if (pid_.load(std::memory_order_acquire) != 0) {
            active_.store(false, std::memory_order_release);
            // The exit handler of the Sanitizer waits in such a child for a lock of the driver
            // that a thread of the parent held at the fork. This one runs first and ends the
            // child before it.
            on_exit([](int status, void*) {
                std::fflush(nullptr);
                _exit(status);
            }, nullptr);
        }
    }

    void OnModuleLoaded(const Sanitizer_ResourceModuleData& data) {
        if (!Attach()) {
            return;
        }
        int index = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            index = next_module_++;
            modules_[data.module] = index;
            // A later module may take the handle of an unloaded one.
            Forget(data.module);
        }
        // Every patched instruction slows its kernel, even where nothing records, so a
        // module without a kernel to record keeps its own code.
        if (!settings_.kernel_filter.empty() &&
            !lanescope::NamesFunction(data.pCubin, data.cubinSize, settings_.kernel_filter)) {
            return;
        }
        if (data.pCubin != nullptr && data.cubinSize > 0) {
            WriteFile(Path("module-" + std::to_string(index) + ".cubin"), data.pCubin, data.cubinSize);
        }
        bool patched = false;
        {
            // The driver holds a lock here that a launch call which switches patches may wait
            // for, so this never waits for that call. The module then gets its patches at its
            // first launch.
            std::unique_lock<std::mutex> patch(patch_mutex_, std::try_to_lock);
            if (!patch.owns_lock()) {
                std::lock_guard<std::mutex> lock(mutex_);
                patched_modules_.insert(data.module);
                resting_modules_[data.module] = data.context;
                return;
            }
            patched = PatchModule(data.context, data.module);
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (patched) {
            patched_modules_.insert(data.module);
        } else {
            ++modules_without_patches_;
        }
    }

    void OnModuleUnloaded(CUmodule module) {
        std::lock_guard<std::mutex> lock(mutex_);
        Forget(module);
    }

    // A launch without a buffer still runs every patch of its module, which can slow it a
    // hundredfold. A module therefore goes without its patches while only kernels whose
    // launches are over run, and gets them back before another kernel of it launches. This
    // happens before the launch call starts, since the driver may hold its locks in the
    // launch callback, where the Sanitizer would wait for them forever.
    void OnLaunchCall(CUcontext context, CUfunction function) {
        if (!Active() || launch_call.function != nullptr) {
            return;
        }
        launch_call.function = function;
        CUmodule module = FunctionModule(function);
        {
            std::unique_lock<std::mutex> lock(mutex_);
            auto found = ended_functions_.find(function);
            const bool ended =
                found != ended_functions_.end() && (module == nullptr || found->second == module);
            if (ended) {
                module = found->second;
            }
            if (ended && (resting_modules_.count(module) != 0 || patched_modules_.count(module) == 0)) {
                return;
            }
            if (ended) {
                SaveFinished(lock, context);
            } else {
                launch_call.module = module;
                launch_call.may_record = true;
                ++launching_[module];
            }
        }
        if (!launch_call.may_record) {
            RestModule(context, module);
        } else if (module != nullptr) {
            WakeModule(module);
        } else {
            WakeModules();
        }
    }

    void OnLaunchCallEnd() {
        if (launch_call.may_record) {
            std::lock_guard<std::mutex> lock(mutex_);
            --launching_[launch_call.module];
        }
        launch_call = LaunchCall{};
    }

    // A graph launches its kernels without a call for each, so every module keeps its patches
    // from the first graph on.
    void KeepPatches() {
        switching_.store(false, std::memory_order_release);
        {
            // A switch that began before ends first.
            std::lock_guard<std::mutex> patch(patch_mutex_);
        }
        WakeModules();
    }

    void OnGraphLaunchBegin() {
        FreedSlots freed;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            CloseGraph(freed);
            graph_launches_[std::this_thread::get_id()] = GraphLaunch{};
        }
        FreeSlots(freed);
    }

    // The nodes of one graph launch come on one thread in turn, before this call.
    void OnGraphLaunchEnd() {
        FreedSlots freed;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            CloseGraph(freed);
        }
        FreeSlots(freed);
    }

    void OnConditionalNode() {
        std::lock_guard<std::mutex> lock(mutex_);
        graph_launches_[std::this_thread::get_id()].runs_vary = true;
    }

    void OnLaunchBegin(const Sanitizer_LaunchData& data, CUcontext queue_context, Sanitizer_StreamHandle queue_stream,
                       bool graph_node) {
        if (!Attach()) {
            return;
        }
        const size_t limit = PinnedLimit(data.device);
        Admission admission = Admit(data, queue_context, queue_stream, limit, graph_node);
        if (graph_node && !admission.admitted) {
            // The last node on a stream gives its data to the others, recorded or not.
            admission.data = GraphData(data.hStream);
        }
        // Every launch gets its own buffer or none, since a launch without one reads whatever
        // pointer the patches of its kernel held before.
        const SanitizerResult result =
            sanitizerSetLaunchCallbackData(data.hLaunch, data.function, data.hStream, admission.data);
        if (result == SANITIZER_SUCCESS || !admission.admitted) {
            return;
        }
        FreedSlots freed;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto found = launches_.find(admission.index);
            if (found != launches_.end() && !found->second.claimed) {
                if (found->second.graph != nullptr) {
                    // The node may never count its exits.
                    found->second.graph->runs_vary = true;
                }
                GiveBack(found->second, freed);
                launches_.erase(found);
            }
            if (graph_node) {
                ++counts_.graph_not_recorded;
            }
        }
        FreeSlots(freed);
        if (!graph_node) {
            Warn("passing the buffer to the patches failed: " + ResultText(result));
        }
    }

    // The synchronization has waited for every launch that its thread queued before it,
    // whatever their exit counts say, since some kernels end CTAs that never run.
    void OnStreamSynchronized(CUcontext context, Sanitizer_StreamHandle stream) {
        std::unique_lock<std::mutex> lock(mutex_);
        SaveSynchronized(lock, context, &stream);
    }

    void OnContextSynchronized(CUcontext context) {
        std::unique_lock<std::mutex> lock(mutex_);
        SaveSynchronized(lock, context, nullptr);
    }

    void OnEventRecorded(CUevent event, CUcontext context, Sanitizer_StreamHandle stream) {
        std::lock_guard<std::mutex> lock(mutex_);
        events_[event] = EventMark{{context, stream}, std::this_thread::get_id(), next_launch_};
    }

    // An event synchronization has waited for the launches that the thread that recorded the
    // event queued before it on its stream, whatever their exit counts say. Other launches
    // count once finished. Timing loops end with one, after which a program may exit.
    void OnEventSynchronized(CUevent event, CUcontext context) {
        std::unique_lock<std::mutex> lock(mutex_);
        auto found = events_.find(event);
        const bool marked = found != events_.end();
        const EventMark mark = marked ? found->second : EventMark{};
        std::vector<u64> claimed = Claim([&](const PendingLaunch& launch) {
            const bool before = marked && !launch.orphan && launch.queue == mark.queue &&
                                launch.thread == mark.thread && launch.index < mark.next_launch;
            return before || (launch.queue.first == context && Finished(launch));
        });
        SaveClaimed(lock, claimed, true);
    }

    void OnEventDestroyed(CUevent event) {
        std::lock_guard<std::mutex> lock(mutex_);
        events_.erase(event);
    }

    // A blocking copy to the host waits for the work before it on its stream, which this
    // synchronization does first.
    void OnBlockingCopy(CUcontext context, Sanitizer_StreamHandle stream) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const std::pair<CUcontext, Sanitizer_StreamHandle> queue{context, stream};
            const bool waiting = std::any_of(launches_.begin(), launches_.end(), [&](const auto& entry) {
                return !entry.second.orphan && entry.second.queue == queue;
            });
            if (!waiting) {
                return;
            }
        }
        if (SanitizerSucceeded(sanitizerStreamSynchronize(stream), "waiting for the launches before a copy")) {
            OnStreamSynchronized(context, stream);
        }
    }

    // A later stream may take the handle of a destroyed one, so the launches of a destroyed
    // stream stay apart from it.
    void OnStreamDestroyed(CUcontext context, Sanitizer_StreamHandle stream) {
        std::lock_guard<std::mutex> lock(mutex_);
        const std::pair<CUcontext, Sanitizer_StreamHandle> queue{context, stream};
        for (auto& [index, launch] : launches_) {
            if (!launch.orphan && launch.queue == queue) {
                launch.orphan = true;
                // A thread that saves the launch still reads its counts on this stream.
                if (!launch.claimed) {
                    launch.stream = nullptr;
                    launch.driver_stream = nullptr;
                }
            }
        }
    }

    // A later context may take the address of a destroyed one, and it needs the patches again.
    // The launches that never finish go with their context, whose memory holds their buffers.
    void OnContextDestroyed(CUcontext context) {
        FreedSlots freed;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            const auto in_context = [context](const PendingLaunch& launch) {
                return launch.context == context || launch.queue.first == context;
            };
            WaitForLaunches(lock, in_context, kLongestWait, true);
            Abandon(in_context, "context");
            auto found = free_slots_.find(context);
            if (found != free_slots_.end()) {
                for (const auto& [capacity, slot] : found->second) {
                    free_bytes_ -= slot.bytes;
                    freed.emplace_back(context, slot);
                }
                free_slots_.erase(found);
            }
            for (const Slot& table : free_tables_[context]) {
                free_bytes_ -= table.bytes;
                freed.emplace_back(context, table);
            }
            free_tables_.erase(context);
            context_patches_.erase(context);
            // The functions of the context end, and later ones may take their handles.
            ended_functions_.clear();
            for (auto module = resting_modules_.begin(); module != resting_modules_.end();) {
                module = module->second == context ? resting_modules_.erase(module) : std::next(module);
            }
            for (auto event = events_.begin(); event != events_.end();) {
                event = event->second.queue.first == context ? events_.erase(event) : std::next(event);
            }
        }
        FreeSlots(freed);
    }

    // Saves every launch that has finished, waits a while for the others while their threads
    // still exit, saves those whose streams have no work left, and writes the manifest of the
    // process.
    void OnExit() {
        if (!Active() || pid_.load(std::memory_order_acquire) != getpid()) {
            return;
        }
        std::string patch_error;
        {
            std::lock_guard<std::mutex> lock(patch_mutex_);
            patch_error = patch_error_;
        }
        std::unique_lock<std::mutex> lock(mutex_);
        if (ended_) {
            return;
        }
        WaitForLaunches(lock, [](const PendingLaunch&) { return true; }, kLongestWait, true);
        std::vector<u64> idle = Claim([](const PendingLaunch& launch) { return launch.stream != nullptr; });
        std::vector<PendingLaunch*> candidates = Launches(idle);
        lock.unlock();
        using QueryStream = CUresult (*)(CUstream);
        static const auto query = reinterpret_cast<QueryStream>(lanescope::DriverSymbol("cuStreamQuery"));
        std::vector<bool> saved(candidates.size(), false);
        for (size_t at = 0; at < candidates.size(); ++at) {
            PendingLaunch& launch = *candidates[at];
            if (query != nullptr && query(launch.driver_stream) == CUDA_SUCCESS) {
                SaveLaunch(launch, true);
                saved[at] = true;
            }
        }
        lock.lock();
        FreedSlots freed;
        for (size_t at = 0; at < candidates.size(); ++at) {
            PendingLaunch& launch = *candidates[at];
            if (saved[at]) {
                CountSaved(launch);
                GiveBack(launch, freed);
                launches_.erase(launch.index);
            } else {
                launch.claimed = false;
            }
        }
        Abandon([](const PendingLaunch&) { return true; }, "exit");
        ended_ = true;
        const std::string manifest = ManifestJson(true);
        ExitReport report = Report();
        lock.unlock();
        // The process ends, which frees the slots with their contexts.
        report.patch_error = patch_error;
        if (report.unpatched_device >= 0) {
            report.unpatched_arch = lanescope::ArchName(report.unpatched_device);
        }
        WriteFile(Path("process.json"), manifest.data(), manifest.size());
        WarnByCause(report);
    }

private:
    // The facts of the exit warnings, copied under the lock.
    struct ExitReport {
        LaunchCounts counts;
        u64 unfinished_at_exit = 0;
        u64 unfinished_at_context_end = 0;
        std::string exit_example;
        std::string context_example;
        size_t pinned_limit = 0;
        std::string allocation_error;
        int modules_without_patches = 0;
        CUdevice unpatched_device = -1;
        std::string unpatched_arch;
        std::string patch_error;
    };

    // Takes the process folder at the first CUDA event of the process. A forked child of a
    // process that recorded cannot use CUDA, and it records nothing.
    bool Attach() {
        const pid_t pid = getpid();
        const pid_t known = pid_.load(std::memory_order_acquire);
        if (known == pid) {
            return true;
        }
        if (known != 0 || !Active()) {
            return false;
        }
        std::lock_guard<std::mutex> attach(attach_mutex_);
        if (pid_.load(std::memory_order_acquire) != 0) {
            return pid_.load(std::memory_order_acquire) == pid;
        }
        started_ = NowNanoseconds();
        folder_ = settings_.out_dir + "/process-" + std::to_string(pid);
        if (mkdir(folder_.c_str(), 0777) != 0 && errno != EEXIST) {
            Warn("cannot make the folder " + folder_);
        }
        std::string manifest;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            manifest = ManifestJson(false, pid);
        }
        WriteFile(Path("process.json"), manifest.data(), manifest.size());
        // The driver registers its exit handlers before this one, which therefore runs first,
        // while the record buffers still exist.
        std::atexit(FinishRecording);
        pid_.store(pid, std::memory_order_release);
        return true;
    }

    // The caller holds patch_mutex_.
    bool PatchesLoaded(CUcontext context) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto found = context_patches_.find(context);
            if (found != context_patches_.end()) {
                return found->second;
            }
        }
        const SanitizerResult result = sanitizerAddPatchesFromFile(settings_.patches.c_str(), context);
        if (result != SANITIZER_SUCCESS && patch_error_.empty()) {
            patch_error_ = "loading the patches " + settings_.patches + " failed: " + ResultText(result);
        }
        std::lock_guard<std::mutex> lock(mutex_);
        return context_patches_[context] = result == SANITIZER_SUCCESS;
    }

    // Returns whether every launch of the module counts its exits, which a launch file needs.
    // The patches of a kind of access that the GPU lacks may fail without harm. The caller
    // holds patch_mutex_.
    bool PatchModule(CUcontext context, CUmodule module) {
        if (!PatchesLoaded(context) ||
            !PatchSucceeded(sanitizerPatchInstructions(SANITIZER_INSTRUCTION_BLOCK_EXIT, module,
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
            const SanitizerResult result = sanitizerPatchInstructions(instruction, module, patch);
            if (result != SANITIZER_SUCCESS && access_patch_warned_.insert(patch).second) {
                Warn(std::string("patching the accesses of ") + patch + " failed: " + ResultText(result));
            }
        }
        return PatchSucceeded(sanitizerPatchModule(module));
    }

    // Notes that no later launch of a kernel records. The driver may name no module for the
    // function of the launch call, which the launch itself names. The caller holds mutex_.
    void EndRecording(const Sanitizer_LaunchData& data) {
        ended_functions_[launch_call.function != nullptr ? launch_call.function : data.function] = data.module;
    }

    // Drops what the recorder knows of a module handle. The caller holds mutex_.
    void Forget(CUmodule module) {
        patched_modules_.erase(module);
        resting_modules_.erase(module);
        for (auto entry = ended_functions_.begin(); entry != ended_functions_.end();) {
            entry = entry->second == module ? ended_functions_.erase(entry) : std::next(entry);
        }
        for (auto entry = overflows_.begin(); entry != overflows_.end();) {
            entry = std::get<0>(entry->first) == module ? overflows_.erase(entry) : std::next(entry);
        }
    }

    // Takes the patches off a module that no launch needs. Called without the locks.
    void RestModule(CUcontext context, CUmodule module) {
        std::lock_guard<std::mutex> patch(patch_mutex_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const bool recording = launching_[module] > 0 || launching_[nullptr] > 0 ||
                                   std::any_of(launches_.begin(), launches_.end(),
                                               [module](const auto& entry) { return entry.second.module == module; });
            if (recording || resting_modules_.count(module) != 0 || !switching_.load(std::memory_order_acquire)) {
                return;
            }
            switching_modules_.insert(module);
        }
        const bool unpatched = sanitizerUnpatchModule(module) == SANITIZER_SUCCESS;
        std::lock_guard<std::mutex> lock(mutex_);
        switching_modules_.erase(module);
        if (unpatched) {
            resting_modules_[module] = context;
        }
    }

    void WakeModules() {
        std::vector<CUmodule> waking;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto& [module, context] : resting_modules_) {
                waking.push_back(module);
            }
            waking.insert(waking.end(), switching_modules_.begin(), switching_modules_.end());
        }
        for (const CUmodule module : waking) {
            WakeModule(module);
        }
    }

    // Gives a module its patches back. Called without the locks.
    void WakeModule(CUmodule module) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (resting_modules_.count(module) == 0 && switching_modules_.count(module) == 0) {
                return;
            }
        }
        std::lock_guard<std::mutex> patch(patch_mutex_);
        CUcontext context = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto found = resting_modules_.find(module);
            if (found == resting_modules_.end()) {
                return;
            }
            context = found->second;
        }
        const bool patched = PatchModule(context, module);
        std::lock_guard<std::mutex> lock(mutex_);
        resting_modules_.erase(module);
        if (!patched) {
            patched_modules_.erase(module);
            ++modules_without_patches_;
        }
    }

    bool PatchSucceeded(SanitizerResult result) {
        if (result != SANITIZER_SUCCESS && patch_error_.empty()) {
            patch_error_ = "patching the module failed: " + ResultText(result);
        }
        return result == SANITIZER_SUCCESS;
    }

    // Ends the graph launch of this thread, whose recorded launches may now finish. The caller
    // holds mutex_ and frees the slots without it.
    void CloseGraph(FreedSlots& freed) {
        auto graph = graph_launches_.find(std::this_thread::get_id());
        if (graph == graph_launches_.end()) {
            return;
        }
        for (auto& [stream, buffer] : graph->second.buffers) {
            buffer->open = false;
            buffer->runs_vary |= graph->second.runs_vary;
            if (buffer->unsaved == 0) {
                ReleaseGraph(*buffer, freed);
            }
        }
        graph_launches_.erase(graph);
    }

    static void* TaggedTable(const GraphBuffer& buffer) {
        return static_cast<char*>(buffer.table.device_header) + lanescope::kGraphTableTag;
    }

    // Returns what the patches get for a node that does not record, which is the table of the
    // nodes before it on its stream, or null.
    void* GraphData(Sanitizer_StreamHandle stream) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto& buffers = graph_launches_[std::this_thread::get_id()].buffers;
        const auto found = buffers.find(stream);
        return found != buffers.end() && found->second->on_device ? TaggedTable(*found->second) : nullptr;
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

    // Queues a launch for the record and returns its device header, or returns no header and
    // counts why the launch goes without a buffer. The launch takes a kept slot and its room
    // under the lock, pins a new slot and reads its facts without it, and joins the queue
    // under the lock again.
    Admission Admit(const Sanitizer_LaunchData& data, CUcontext queue_context, Sanitizer_StreamHandle queue_stream,
                    size_t limit, bool graph_node) {
        PendingLaunch launch;
        launch.kernel = data.functionName ? data.functionName : "";
        launch.module = data.module;
        launch.grid[0] = data.gridDim_x;
        launch.grid[1] = data.gridDim_y;
        launch.grid[2] = data.gridDim_z;
        launch.block[0] = data.blockDim_x;
        launch.block[1] = data.blockDim_y;
        launch.block[2] = data.blockDim_z;
        const std::string& kernel = launch.kernel;
        const u64 ctas = static_cast<u64>(data.gridDim_x) * data.gridDim_y * data.gridDim_z;
        launch.threads = ctas * data.blockDim_x * data.blockDim_y * data.blockDim_z;
        Slot& slot = launch.slot;
        std::string device_facts;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (ended_) {
                return {};
            }
            ++counts_.seen;
            if (kernel_names_.size() < kListedKernels) {
                kernel_names_.insert(kernel);
            }
            if (!FilterMatches(kernel)) {
                ++counts_.filtered;
                EndRecording(data);
                return {};
            }
            if (patched_modules_.count(data.module) == 0) {
                ++counts_.without_patches;
                unpatched_device_ = data.device;
                return {};
            }
            if (settings_.cta_first >= ctas) {
                ++counts_.outside_ctas;
                return {};
            }
            if (settings_.launch_limit > 0) {
                const u64 launches = ++kernel_launches_[{data.module, kernel}];
                if (launches >= settings_.launch_limit) {
                    EndRecording(data);
                }
                if (launches > settings_.launch_limit) {
                    ++counts_.beyond_limit;
                    return {};
                }
            }
            pinned_limit_ = limit;
            SaveFinished(lock, data.context);
            const u32 capacity = WantedCapacity(launch.Shape());
            const u64 larger_bytes = capacity > settings_.capacity ? capacity * sizeof(Record) : 0;
            larger_bytes_ += larger_bytes;
            const auto take = [&](u32 records) {
                return graph_node ? TakeGraphPlace(lock, data, records, limit, &launch)
                                  : TakeSlot(lock, data, records, limit, &slot);
            };
            SlotResult result = take(capacity);
            if (result != SlotResult::kTaken && larger_bytes > 0) {
                larger_bytes_ -= larger_bytes;
                result = take(settings_.capacity);
            }
            if (result == SlotResult::kNoPlace) {
                ++counts_.graph_not_recorded;
                return {};
            }
            if (result != SlotResult::kTaken) {
                ++(result == SlotResult::kNoRoom ? counts_.memory_limit : counts_.allocation_failed);
                return {};
            }
            const auto overflow = overflows_.find(launch.Shape());
            if (overflow != overflows_.end() && slot.capacity >= overflow->second.accesses) {
                overflow->second.made_up = true;
            }
            auto facts = device_facts_.find(data.device);
            if (facts != device_facts_.end()) {
                device_facts = facts->second;
            }
        }
        // The copy runs before the launch on its stream, and the pinned source never changes.
        const SanitizerResult copied =
            graph_node ? CopyGraphPlace(launch, data.hStream)
                       : sanitizerMemcpyHostToDeviceAsync(slot.device_header, slot.host, sizeof(LaunchHeader),
                                                          data.hStream);
        if (!SanitizerSucceeded(copied, "copying the buffer header")) {
            std::lock_guard<std::mutex> lock(mutex_);
            GiveUp(launch, data);
            return {};
        }
        SanitizerSucceeded(sanitizerGetFunctionPcAndSize(data.module, data.functionName, &launch.function_pc,
                                                         &launch.function_size),
                           "finding the start PC of " + kernel);
        const bool new_device = device_facts.empty();
        if (new_device) {
            device_facts = ", \"arch\": \"" + lanescope::ArchName(data.device) +
                           "\", \"device\": " + lanescope::DeviceLimitsJson(data.device);
        }
        launch.cluster[0] = data.clusterDim_x;
        launch.cluster[1] = data.clusterDim_y;
        launch.cluster[2] = data.clusterDim_z;
        launch.facts = ", \"cluster\": " + JsonTriple(launch.cluster) + lanescope::FunctionFactsJson(data.function) +
                       lanescope::ActiveBlocksJson(data.function,
                                                   data.blockDim_x * data.blockDim_y * data.blockDim_z) +
                       device_facts;
        launch.context = data.context;
        launch.device = data.device;
        launch.queue = {queue_context, queue_stream};
        // The stream of the graph launch waits for its nodes, whose own streams the driver holds.
        launch.stream = graph_node ? data.hApiStream : data.hStream;
        launch.driver_stream = graph_node ? data.apiStream : data.stream;
        launch.thread = std::this_thread::get_id();
        launch.pinned_limit = limit;
        std::lock_guard<std::mutex> lock(mutex_);
        if (new_device) {
            device_facts_.emplace(data.device, device_facts);
        }
        if (ended_) {
            GiveUp(launch, data);
            return {};
        }
        auto module = modules_.find(data.module);
        launch.module_index = module != modules_.end() ? module->second : -1;
        launch.index = next_launch_++;
        Admission admission{slot.device_header, true, launch.index};
        if (graph_node) {
            admission.data = TaggedTable(*launch.graph);
            ++launch.graph->unsaved;
        }
        launches_.emplace(admission.index, std::move(launch));
        return admission;
    }

    // Takes back the buffer of a launch that never joined the queue. The caller holds mutex_.
    void GiveUp(const PendingLaunch& launch, const Sanitizer_LaunchData& data) {
        if (launch.graph != nullptr) {
            launch.graph->runs_vary = true;
            return;
        }
        pending_bytes_[data.device] -= launch.slot.bytes;
        KeepSlot(data.context, launch.slot);
    }

    enum class SlotResult { kTaken, kNoRoom, kNoMemory, kNoPlace };

    // Gives a node of the graph launch of this thread a place in the table of its stream, and the
    // records of the table room for `records` more where the pinned limit allows it. The nodes
    // share the records past that, and each file says how many accesses of its launch had none.
    // The lock opens as in TakeSlot.
    SlotResult TakeGraphPlace(std::unique_lock<std::mutex>& lock, const Sanitizer_LaunchData& data, u32 records,
                              size_t limit, PendingLaunch* launch) {
        GraphLaunch& graph = graph_launches_[std::this_thread::get_id()];
        std::shared_ptr<GraphBuffer>& buffer = graph.buffers[data.hStream];
        if (buffer == nullptr) {
            auto taken = std::make_shared<GraphBuffer>();
            taken->context = data.context;
            taken->device = data.device;
            taken->pinned_limit = limit;
            if (!TakeTable(lock, *taken)) {
                graph.buffers.erase(data.hStream);
                return SlotResult::kNoMemory;
            }
            buffer = std::move(taken);
        }
        GraphTable& table = *buffer->host();
        const u32 place = lanescope::graph_place(table, data.gridId);
        if (table.nodes[place].grid != 0) {
            buffer->runs_vary = true;
            return SlotResult::kNoPlace;
        }
        if (buffer->nodes.size() >= kMostGraphKernels) {
            return SlotResult::kNoPlace;
        }
        const u32 segment_records = table.pool.segment_records;
        while (buffer->capacity() < buffer->wanted + records && MayGrow(graph, *buffer, segment_records)) {
            Slot segment;
            const SlotResult result = TakeSlot(lock, data, segment_records, limit, &segment);
            if (result != SlotResult::kTaken) {
                if (buffer->segments.empty()) {
                    return result;
                }
                break;
            }
            buffer->segments.push_back(segment);
            table.pool.segment[table.pool.segments++] = segment.records();
        }
        buffer->wanted += records;
        GraphNode& node = table.nodes[place];
        node.header = LaunchHeader{settings_.cta_first, settings_.cta_count, &node.counters, nullptr, 0, 0, records, 0};
        node.threads = launch->threads;
        node.grid = data.gridId + 1;
        buffer->nodes.push_back({place, records, launch->threads});
        launch->graph = buffer;
        launch->graph_place = place;
        launch->slot.host = &node;
        launch->slot.device_header = &buffer->on_gpu()->nodes[place];
        launch->slot.capacity = records;
        return SlotResult::kTaken;
    }

    // A graph launch leaves room for the first segments of streams that its later nodes run on.
    static bool MayGrow(const GraphLaunch& graph, const GraphBuffer& buffer, u32 segment_records) {
        if (buffer.segments.empty()) {
            return true;
        }
        size_t others = 0;
        for (const auto& [stream, other] : graph.buffers) {
            others += other.get() != &buffer ? other->bytes() : 0;
        }
        return buffer.segments.size() < lanescope::kPoolSegments &&
               others + buffer.bytes() + kSparedSegments * SlotBytes(segment_records) <= buffer.pinned_limit;
    }

    // Gives a buffer a kept table or a new one. The lock opens while it pins one.
    bool TakeTable(std::unique_lock<std::mutex>& lock, GraphBuffer& buffer) {
        std::vector<Slot>& kept = free_tables_[buffer.context];
        buffer.table.bytes = sizeof(GraphTable);
        pending_bytes_[buffer.device] += buffer.table.bytes;
        if (!kept.empty()) {
            buffer.table = kept.back();
            kept.pop_back();
            free_bytes_ -= buffer.table.bytes;
        } else {
            lock.unlock();
            std::string error;
            const bool pinned = Pin(buffer.context, sizeof(GraphTable), sizeof(GraphTable), &buffer.table, &error);
            lock.lock();
            if (!pinned) {
                pending_bytes_[buffer.device] -= buffer.table.bytes;
                allocation_error_ = allocation_error_.empty() ? error : allocation_error_;
                return false;
            }
        }
        buffer.host()->pool.segment_records = std::max(settings_.capacity, kLeastSegment);
        return true;
    }

    // Copies the place of a node to the device before the node runs. Its stream runs the copies
    // and the nodes in turn, and a stream of its own may run ahead of the others. Therefore,
    // each stream has its own table. The first copy clears the table of an earlier launch.
    static SanitizerResult CopyGraphPlace(const PendingLaunch& launch, Sanitizer_StreamHandle stream) {
        GraphBuffer& buffer = *launch.graph;
        GraphTable* host = buffer.host();
        if (!buffer.on_device) {
            const SanitizerResult result =
                sanitizerMemcpyHostToDeviceAsync(buffer.on_gpu(), host, sizeof(GraphTable), stream);
            buffer.on_device = result == SANITIZER_SUCCESS;
            return result;
        }
        const SanitizerResult result =
            sanitizerMemcpyHostToDeviceAsync(&buffer.on_gpu()->pool, &host->pool, sizeof(RecordPool), stream);
        return result != SANITIZER_SUCCESS
                   ? result
                   : sanitizerMemcpyHostToDeviceAsync(launch.slot.device_header, launch.slot.host, sizeof(GraphNode),
                                                      stream);
    }

    // Returns the records that a launch needs once an earlier one of its shape has overflowed, or
    // the first size, also where the records would pass the bytes left for larger buffers. The
    // caller holds mutex_.
    u32 WantedCapacity(const LaunchShape& shape) const {
        const auto found = overflows_.find(shape);
        if (found == overflows_.end()) {
            return settings_.capacity;
        }
        const u64 records = found->second.accesses;
        const u64 most = settings_.larger_bytes / (found->second.made_up ? kRepeatPart : 1);
        const bool grows = records <= largest_capacity_ && larger_bytes_ + records * sizeof(Record) <= most;
        return grows ? static_cast<u32>(records) : settings_.capacity;
    }

    // Gives a launch a kept slot or a new one, whose bytes count as pending. The lock opens while
    // it waits for room and while it pins, and it returns with the lock held.
    SlotResult TakeSlot(std::unique_lock<std::mutex>& lock, const Sanitizer_LaunchData& data, u32 capacity,
                        size_t limit, Slot* slot) {
        const size_t bytes = SlotBytes(capacity);
        const bool larger = capacity > settings_.capacity;
        if (larger && KeptSlot(data.context, capacity) == free_slots_[data.context].end() &&
            bytes > lanescope::AvailableHostMemory() / kImportCopies) {
            return SlotResult::kNoMemory;
        }
        if (!WaitForRoom(lock, data.device, bytes, limit)) {
            return SlotResult::kNoRoom;
        }
        const auto kept = KeptSlot(data.context, capacity);
        if (kept != free_slots_[data.context].end()) {
            *slot = kept->second;
            free_slots_[data.context].erase(kept);
            free_bytes_ -= slot->bytes;
            pending_bytes_[data.device] += slot->bytes;
            return SlotResult::kTaken;
        }
        // One failed allocation stops the others, since each would fail and warn as well.
        if (!allocation_error_.empty()) {
            return SlotResult::kNoMemory;
        }
        pending_bytes_[data.device] += bytes;
        const FreedSlots freed = MakeRoom(data.context, data.device, limit);
        lock.unlock();
        FreeSlots(freed);
        std::string error;
        const bool pinned = PinSlot(data.context, capacity, slot, &error);
        lock.lock();
        if (pinned) {
            return SlotResult::kTaken;
        }
        pending_bytes_[data.device] -= bytes;
        if (larger) {
            largest_capacity_ = std::min<u64>(largest_capacity_, capacity - 1);
        } else if (allocation_error_.empty()) {
            allocation_error_ = error;
        }
        return SlotResult::kNoMemory;
    }

    // Finds the smallest kept slot that holds the records, unless it holds more than twice as
    // many. A launch at the first size takes no larger slot. The caller holds mutex_.
    std::multimap<u32, Slot>::iterator KeptSlot(CUcontext context, u32 capacity) {
        auto& kept = free_slots_[context];
        const auto found = kept.lower_bound(capacity);
        const u32 most = capacity > settings_.capacity ? 2 * capacity : capacity;
        return found != kept.end() && found->first <= most ? found : kept.end();
    }

    // Gives up kept slots of a context, the largest first, until the kept and the pending ones fit
    // the limit together. The caller holds mutex_ and frees them without it.
    FreedSlots MakeRoom(CUcontext context, CUdevice device, size_t limit) {
        FreedSlots freed;
        auto& kept = free_slots_[context];
        while (!kept.empty() && free_bytes_ + pending_bytes_[device] > limit) {
            const auto largest = std::prev(kept.end());
            free_bytes_ -= largest->second.bytes;
            freed.emplace_back(context, largest->second);
            kept.erase(largest);
        }
        return freed;
    }

    // Returns the pinned memory that unfinished and kept buffers may hold on a device. The
    // driver gives the memory of the device without the lock.
    size_t PinnedLimit(CUdevice device) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto found = pinned_limits_.find(device);
            if (found != pinned_limits_.end()) {
                return found->second;
            }
        }
        size_t limit = kPinnedBytes;
        for (const size_t memory : {lanescope::DeviceMemory(device), lanescope::HostMemory()}) {
            if (memory > 0) {
                limit = std::min(limit, memory / 4);
            }
        }
        std::lock_guard<std::mutex> lock(mutex_);
        pinned_limits_.emplace(device, limit);
        return limit;
    }

    // Unfinished launches hold their buffers. Past the pinned limit, a new launch waits a while
    // for older ones to finish, since a program that queues launches far ahead of the GPU
    // would otherwise go unrecorded. Returns with the lock held.
    bool WaitForRoom(std::unique_lock<std::mutex>& lock, CUdevice device, size_t bytes, size_t limit) {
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
        // The launches of a graph start only after the last of its nodes has its buffer.
        const auto started = [device](const PendingLaunch& launch) {
            return launch.device == device && (launch.graph == nullptr || !launch.graph->open);
        };
        WaitForLaunches(lock, started, kRoomWait, false, [&] { return !full(); });
        if (full()) {
            stalled_exits_[device] = ExitedOn(device);
            return false;
        }
        stalled_exits_.erase(device);
        return true;
    }

    u64 ExitedOn(CUdevice device) const {
        u64 exited = 0;
        for (const auto& [index, launch] : launches_) {
            if (launch.device == device) {
                exited += ExitedThreads(launch);
            }
        }
        return exited;
    }

    // Marks the launches that `select` picks among those that no thread saves yet as claimed
    // by this thread, and returns their numbers. The caller holds the lock.
    template <typename Select>
    std::vector<u64> Claim(Select select) {
        std::vector<u64> claimed;
        for (auto& [index, launch] : launches_) {
            if (!launch.claimed && select(launch)) {
                launch.claimed = true;
                claimed.push_back(index);
            }
        }
        return claimed;
    }

    // A claimed launch stays in place until its claimer erases it, which keeps the pointers valid.
    std::vector<PendingLaunch*> Launches(const std::vector<u64>& indices) {
        std::vector<PendingLaunch*> found;
        for (const u64 index : indices) {
            found.push_back(&launches_.at(index));
        }
        return found;
    }

    // Saves the claimed launches without the lock, reading the counts of each from its device
    // header first where `read_device` holds, and returns with the lock held.
    void SaveClaimed(std::unique_lock<std::mutex>& lock, const std::vector<u64>& claimed, bool read_device) {
        if (claimed.empty()) {
            return;
        }
        const std::vector<PendingLaunch*> saving = Launches(claimed);
        lock.unlock();
        for (PendingLaunch* launch : saving) {
            SaveLaunch(*launch, read_device);
        }
        lock.lock();
        FreedSlots freed;
        bool many = false;
        for (PendingLaunch* launch : saving) {
            many |= CountSaved(*launch) && counts_.saved == kManyLaunches && settings_.launch_limit == 0;
            if (launch->accesses > launch->slot.capacity) {
                Overflow& overflow = overflows_[launch->Shape()];
                if (launch->accesses > overflow.accesses) {
                    overflow = {launch->accesses, false};
                }
            }
            GiveBack(*launch, freed);
            launches_.erase(launch->index);
        }
        if (!freed.empty() || many) {
            lock.unlock();
            FreeSlots(freed);
            if (many) {
                Warn("process " + std::to_string(getpid()) +
                     " has recorded 10,000 launches and goes on, with two files for each. "
                     "--launches N records only the first N of each kernel");
            }
            lock.lock();
        }
    }

    // Saves the selected launches as they finish, until none is left, `enough` holds, the time
    // runs out, or, with `stall`, their threads stop exiting. The lock opens between polls for
    // the callbacks of other threads, and the wait returns with it held.
    template <typename Select, typename Enough = bool (*)()>
    void WaitForLaunches(std::unique_lock<std::mutex>& lock, Select select, std::chrono::seconds longest, bool stall,
                         Enough enough = [] { return false; }) {
        const auto start = std::chrono::steady_clock::now();
        auto moved = start;
        u64 last = ~u64{0};
        while (true) {
            SaveClaimed(lock, Claim([](const PendingLaunch& launch) { return Finished(launch); }), false);
            u64 exited = 0;
            bool waiting = false;
            for (const auto& [index, launch] : launches_) {
                if (select(launch)) {
                    waiting = true;
                    exited += ExitedThreads(launch);
                }
            }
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

    // Records the selected launches that never finished, which give their buffers up with their
    // contexts. A launch that another thread saves stays with it. The caller holds the lock.
    template <typename Select>
    void Abandon(Select select, const char* cause) {
        for (auto entry = launches_.begin(); entry != launches_.end();) {
            const PendingLaunch& launch = entry->second;
            if (launch.claimed || !select(launch)) {
                ++entry;
                continue;
            }
            pending_bytes_[launch.device] -= launch.slot.bytes;
            pinned_bytes_ -= launch.slot.bytes;
            if (launch.graph != nullptr && --launch.graph->unsaved == 0) {
                pending_bytes_[launch.device] -= launch.graph->bytes();
                pinned_bytes_ -= launch.graph->bytes();
            }
            unfinished_.push_back("{\"kernel\": " + JsonText(launch.kernel) +
                                  ", \"exited\": " + std::to_string(ExitedThreads(launch)) +
                                  ", \"threads\": " + std::to_string(launch.threads) + ", \"cause\": \"" + cause +
                                  "\"}");
            if (cause == std::string("exit")) {
                ++unfinished_at_exit_;
            } else {
                ++unfinished_at_context_end_;
            }
            entry = launches_.erase(entry);
        }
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
    // The kernels of a graph share their records and finish together.
    static bool Finished(const PendingLaunch& launch) {
        return launch.graph != nullptr ? launch.graph->Finished() : ExitedThreads(launch) >= launch.threads;
    }

    // The records of a kernel that a graph launch ran more than once are mixed.
    static bool RanOnce(const PendingLaunch& launch) {
        const u64 exited = ExitedThreads(launch);
        return launch.graph == nullptr || (exited > 0 && exited <= launch.threads);
    }

    // Writes the files of a claimed launch, after reading its counts from the device where
    // `read_device` holds. The launches of one graph buffer are claimed together. Called without
    // the lock.
    void SaveLaunch(PendingLaunch& launch, bool read_device) const {
        GraphBuffer* graph = launch.graph.get();
        if (graph == nullptr && read_device) {
            ReadDeviceCounts(launch);
        } else if (graph != nullptr && !graph->split) {
            CountGraphRecords(*graph, launch.stream);
            SplitGraphRecords(*graph);
        }
        launch.recorded = RanOnce(launch);
        if (launch.recorded) {
            WriteLaunchFiles(launch);
        }
        if (graph != nullptr && ++graph->written == graph->unsaved) {
            // The next launch of the segments reads zeros wherever its warps write nothing.
            u64 used = graph->used;
            for (const Slot& segment : graph->segments) {
                const u64 records = std::min<u64>(used, graph->host()->pool.segment_records);
                std::memset(segment.records(), 0, records * sizeof(Record));
                used -= records;
            }
        }
    }

    // Notes the fate of a saved launch and returns whether it has files. The caller holds the lock.
    bool CountSaved(const PendingLaunch& launch) {
        if (launch.recorded) {
            ++counts_.saved;
            counts_.graph_crowded_out += launch.crowded_out;
        } else if (launch.graph->runs_vary && ExitedThreads(launch) == 0) {
            // The body of a conditional node that did not run launched nothing.
            --counts_.seen;
        } else {
            ++counts_.graph_not_recorded;
        }
        return launch.recorded;
    }

    // Sets the records that the nodes of a graph launch have taken. Counts that the last exits
    // did not give come from the device, once the stream of the graph launch is idle.
    static void CountGraphRecords(GraphBuffer& graph, Sanitizer_StreamHandle stream) {
        GraphTable* host = graph.host();
        if (graph.Finished()) {
            for (const GraphBuffer::Node& node : graph.nodes) {
                graph.used += std::min<u64>(host->nodes[node.place].counters.count, node.capacity);
            }
        } else {
            const auto device = std::make_unique<GraphTable>();
            if (SanitizerSucceeded(sanitizerMemcpyDeviceToHost(device.get(), graph.on_gpu(), sizeof(GraphTable), stream),
                                   "reading the counts of a graph launch")) {
                graph.used = device->taken;
                for (const GraphBuffer::Node& node : graph.nodes) {
                    const LaunchHeader& header = device->nodes[node.place].header;
                    host->nodes[node.place].counters = Counters{header.taken, header.exits};
                }
            }
        }
        graph.used = std::min(graph.used, graph.capacity());
    }

    static Record& GraphRecord(const GraphBuffer& graph, u64 at) {
        const u32 segment_records = graph.host()->pool.segment_records;
        return graph.host()->pool.segment[at / segment_records][at % segment_records];
    }

    static void SplitGraphRecords(GraphBuffer& graph) {
        for (u64 at = 0; at < graph.used; ++at) {
            graph.node_records[GraphRecord(graph, at).warp >> lanescope::kWarpBits].push_back(static_cast<u32>(at));
        }
        graph.split = true;
    }

    // Returns the records of one kernel of a graph launch in the order of a launch outside graphs.
    static std::vector<Record> NodeRecords(const PendingLaunch& launch) {
        std::vector<Record> records;
        const std::vector<u32>& taken = launch.graph->node_records[launch.graph_place];
        records.reserve(taken.size());
        for (const u32 at : taken) {
            records.push_back(GraphRecord(*launch.graph, at));
            records.back().warp &= (1u << lanescope::kWarpBits) - 1;
        }
        return records;
    }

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

    // Saves the launches of a context that have finished. The caller holds the lock.
    void SaveFinished(std::unique_lock<std::mutex>& lock, CUcontext context) {
        SaveClaimed(lock, Claim([context](const PendingLaunch& launch) {
                        return (launch.context == context || launch.queue.first == context) && Finished(launch);
                    }),
                    false);
    }

    // A launch that another thread queued may have come after the start of the synchronization,
    // and it counts only once finished.
    void SaveSynchronized(std::unique_lock<std::mutex>& lock, CUcontext context, const Sanitizer_StreamHandle* stream) {
        const std::thread::id thread = std::this_thread::get_id();
        std::vector<u64> claimed = Claim([&](const PendingLaunch& launch) {
            if (launch.queue.first != context && launch.context != context) {
                return false;
            }
            const bool waited = stream == nullptr || (!launch.orphan && launch.queue.second == *stream);
            return (waited && launch.thread == thread) || Finished(launch);
        });
        SaveClaimed(lock, claimed, true);
    }

    // Pins cleared host memory and allocates device memory beside it. Called without the lock.
    bool Pin(CUcontext context, size_t bytes, size_t device_bytes, Slot* pinned, std::string* error) {
        Slot slot;
        slot.bytes = bytes;
        SanitizerResult result = sanitizerAllocHost(context, &slot.host, slot.bytes);
        if (result != SANITIZER_SUCCESS) {
            *error = ResultText(result);
            return false;
        }
        result = sanitizerAlloc(context, &slot.device_header, device_bytes);
        if (result != SANITIZER_SUCCESS) {
            *error = ResultText(result);
            sanitizerFreeHost(context, slot.host);
            return false;
        }
        std::memset(slot.host, 0, slot.bytes);
        std::lock_guard<std::mutex> lock(mutex_);
        pinned_bytes_ += slot.bytes;
        most_pinned_bytes_ = std::max(most_pinned_bytes_, pinned_bytes_);
        *pinned = slot;
        return true;
    }

    // Pins a new slot. Called without the lock.
    bool PinSlot(CUcontext context, u32 capacity, Slot* pinned, std::string* error) {
        Slot slot;
        if (!Pin(context, SlotBytes(capacity), sizeof(LaunchHeader), &slot, error)) {
            return false;
        }
        slot.capacity = capacity;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++pinned_slots_;
        }
        auto* header = static_cast<LaunchHeader*>(slot.host);
        *header = LaunchHeader{settings_.cta_first, settings_.cta_count, slot.counters(), slot.records(), 0, 0,
                               capacity, 0};
        *pinned = slot;
        return true;
    }

    // Called without the lock.
    void FreeSlots(const FreedSlots& freed) {
        for (const auto& [context, slot] : freed) {
            SanitizerSucceeded(sanitizerFreeHost(context, slot.host), "freeing the record buffer");
            SanitizerSucceeded(sanitizerFree(context, slot.device_header), "freeing the buffer header");
            std::lock_guard<std::mutex> lock(mutex_);
            pinned_bytes_ -= slot.bytes;
        }
    }

    // A slot past the limit goes to `freed`, except for one per context, without which each
    // launch would pin and clear a slot larger than the limit anew. A slot larger than the first
    // size stays past the limit only alone. The caller holds the lock.
    void GiveBackSlot(CUcontext context, CUdevice device, size_t limit, const Slot& slot, FreedSlots& freed) {
        pending_bytes_[device] -= slot.bytes;
        const bool fits = free_bytes_ + pending_bytes_[device] + slot.bytes <= limit;
        const bool alone = slot.capacity > settings_.capacity ? free_bytes_ == 0 : free_slots_[context].empty();
        if (fits || alone) {
            KeepSlot(context, slot);
        } else {
            freed.emplace_back(context, slot);
        }
    }

    // Gives back the slot of a launch, or the buffer of a graph launch with its last kernel. The
    // caller holds the lock.
    void GiveBack(const PendingLaunch& launch, FreedSlots& freed) {
        if (launch.graph == nullptr) {
            GiveBackSlot(launch.context, launch.device, launch.pinned_limit, launch.slot, freed);
        } else if (--launch.graph->unsaved == 0 && !launch.graph->open) {
            ReleaseGraph(*launch.graph, freed);
        }
    }

    // The caller holds the lock.
    void ReleaseGraph(GraphBuffer& buffer, FreedSlots& freed) {
        for (const Slot& segment : buffer.segments) {
            GiveBackSlot(buffer.context, buffer.device, buffer.pinned_limit, segment, freed);
        }
        std::memset(buffer.table.host, 0, buffer.table.bytes);
        pending_bytes_[buffer.device] -= buffer.table.bytes;
        free_bytes_ += buffer.table.bytes;
        free_tables_[buffer.context].push_back(buffer.table);
    }

    void KeepSlot(CUcontext context, const Slot& slot) {
        free_slots_[context].emplace(slot.capacity, slot);
        free_bytes_ += slot.bytes;
    }

    // Writes the files of a claimed launch, whose counters and records in pinned host memory
    // are complete, and clears them for the next launch of the slot. Called without the lock.
    void WriteLaunchFiles(PendingLaunch& launch) const {
        Counters* counters = launch.slot.counters();
        launch.accesses = counters->count;
        const bool in_graph = launch.graph != nullptr;
        const std::vector<Record> split = in_graph ? NodeRecords(launch) : std::vector<Record>{};
        const Record* records = in_graph ? split.data() : launch.slot.records();
        const u64 count = in_graph ? split.size() : std::min<u64>(launch.accesses, launch.slot.capacity);
        launch.crowded_out = count < std::min<u64>(launch.accesses, launch.slot.capacity);
        const std::string stem = "launch-" + std::to_string(launch.index);
        WriteFile(Path(stem + ".bin"), records, count * sizeof(Record));
        const std::string json =
            "{\"format\": " + std::to_string(kFormatVersion) +
            ", \"pid\": " + std::to_string(pid_.load(std::memory_order_acquire)) +
            ", \"kernel\": " + JsonText(launch.kernel) + ", \"launch\": " + std::to_string(launch.index) +
            ", \"module\": " + std::to_string(launch.module_index) +
            ", \"function_pc\": " + std::to_string(launch.function_pc) +
            ", \"function_size\": " + std::to_string(launch.function_size) + ", \"grid\": " + JsonTriple(launch.grid) +
            ", \"block\": " + JsonTriple(launch.block) + launch.facts + ", \"records\": " + std::to_string(count) +
            ", \"dropped\": " + std::to_string(launch.accesses - count) +
            ", \"capacity\": " + std::to_string(launch.slot.capacity) +
            ", \"cta_first\": " + std::to_string(settings_.cta_first) +
            ", \"cta_count\": " + std::to_string(settings_.cta_count) +
            ", \"exited\": " + std::to_string(ExitedThreads(launch)) +
            ", \"threads\": " + std::to_string(launch.threads) +
            ", \"record_bytes\": " + std::to_string(sizeof(Record)) + "}\n";
        WriteFile(Path(stem + ".json"), json.data(), json.size());
        if (!in_graph) {
            // The next launch of the slot reads zeros wherever its warps write nothing.
            std::memset(counters, 0, sizeof(Counters) + count * sizeof(Record));
        }
    }

    // The caller holds the lock.
    std::string ManifestJson(bool ended, pid_t pid = 0) const {
        std::string unfinished;
        for (const std::string& launch : unfinished_) {
            unfinished += (unfinished.empty() ? "" : ", ") + launch;
        }
        std::string kernels;
        for (const std::string& name : kernel_names_) {
            kernels += (kernels.empty() ? "" : ", ") + JsonText(name);
        }
        return "{\"format\": " + std::to_string(kFormatVersion) +
               ", \"pid\": " + std::to_string(pid != 0 ? pid : pid_.load(std::memory_order_acquire)) +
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
               ", \"pinned_slots\": " + std::to_string(pinned_slots_) +
               ", \"most_pinned_bytes\": " + std::to_string(most_pinned_bytes_) +
               ", \"unfinished\": [" + unfinished + "], \"kernels\": [" + kernels + "]}\n";
    }

    // The caller holds the lock.
    ExitReport Report() const {
        ExitReport report;
        report.counts = counts_;
        report.unfinished_at_exit = unfinished_at_exit_;
        report.unfinished_at_context_end = unfinished_at_context_end_;
        report.exit_example = UnfinishedExample("exit");
        report.context_example = UnfinishedExample("context");
        report.pinned_limit = pinned_limit_;
        report.allocation_error = allocation_error_;
        report.modules_without_patches = modules_without_patches_;
        report.unpatched_device = counts_.without_patches > 0 ? unpatched_device_ : -1;
        return report;
    }

    void WarnByCause(const ExitReport& report) const {
        const auto launches = [](u64 count) { return count == 1 ? std::string("1 launch has") : std::to_string(count) + " launches have"; };
        if (report.unfinished_at_exit > 0) {
            Warn(launches(report.unfinished_at_exit) +
                 " no launch files, since they had not finished when the program exited, with " + report.exit_example +
                 ". A cudaDeviceSynchronize or a copy of the result before the end of the program records them");
        }
        if (report.unfinished_at_context_end > 0) {
            Warn(launches(report.unfinished_at_context_end) +
                 " no launch files, since their context was destroyed before they finished, with " +
                 report.context_example);
        }
        if (report.counts.memory_limit > 0) {
            Warn(launches(report.counts.memory_limit) +
                 " no launch files, since the launches before them held the pinned memory of the recorder (" +
                 std::to_string(report.pinned_limit >> 20) +
                 " MB at most) for 10 s, and neither their exit counts nor a synchronization showed them done. A "
                 "smaller --capacity records more of them");
        }
        if (report.counts.allocation_failed > 0) {
            Warn(launches(report.counts.allocation_failed) + " no launch files, since allocating a record buffer of " +
                 std::to_string(SlotBytes(settings_.capacity)) + " bytes failed (" + report.allocation_error +
                 "). A smaller --capacity needs less memory");
        }
        if (report.counts.without_patches > 0) {
            Warn(launches(report.counts.without_patches) + " no launch files, since the recorder could not patch " +
                 std::to_string(report.modules_without_patches) + " of their modules: " + report.patch_error +
                 ". The GPU is " + report.unpatched_arch +
                 ", and lanescope record without --arch builds the patches for it");
        }
        if (report.counts.graph_crowded_out > 0) {
            Warn(launches(report.counts.graph_crowded_out) +
                 " low counts, since the kernels of one launch of a CUDA graph share at most " +
                 std::to_string(report.pinned_limit >> 20) +
                 " MB of record buffers. --kernel or fewer thread blocks, such as --ctas 0:8, leaves more room for "
                 "each. A larger --capacity does not");
        }
        if (report.counts.graph_not_recorded > 0) {
            Warn(launches(report.counts.graph_not_recorded) +
                 " no launch files, since they ran in CUDA graphs that ran their kernel more than once in one graph "
                 "launch, as a while node does, or that hold more than " +
                 std::to_string(kMostGraphKernels) + " kernels on one stream. Turn the "
                 "graphs off in the program to record their kernels, such as with MLX_USE_CUDA_GRAPHS=0 for MLX, "
                 "XLA_FLAGS=\"--xla_gpu_enable_command_buffer=''\" for JAX, or torch.compile without "
                 "mode=\"reduce-overhead\" for PyTorch");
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

    const Settings settings_;
    std::atomic<bool> active_{true};
    // Written once, under attach_mutex_, after the folder and the start time.
    std::atomic<pid_t> pid_{0};
    long long started_ = 0;
    std::string folder_;
    std::mutex attach_mutex_;
    // Off once the program makes a graph, which keeps every module patched.
    std::atomic<bool> switching_{true};
    // Serializes the patch calls, and guards their errors. A thread takes mutex_ after it.
    std::mutex patch_mutex_;
    std::set<std::string> access_patch_warned_;
    std::string patch_error_;
    // Guards everything below.
    std::mutex mutex_;
    bool ended_ = false;
    std::map<CUmodule, int> modules_;
    std::set<CUmodule> patched_modules_;
    std::map<CUcontext, bool> context_patches_;
    // The patched modules that go without their patches now, and those that lose them now.
    std::map<CUmodule, CUcontext> resting_modules_;
    std::set<CUmodule> switching_modules_;
    // The calls in progress that launch a kernel of each module that may record, with those of
    // an unknown module under null.
    std::map<CUmodule, int> launching_;
    // The kernels that no later launch records, with their modules.
    std::map<CUfunction, CUmodule> ended_functions_;
    CUdevice unpatched_device_ = -1;
    int modules_without_patches_ = 0;
    // The unsaved launches by their numbers, in the order of their launches.
    std::map<u64, PendingLaunch> launches_;
    std::map<CUevent, EventMark> events_;
    // The kept slots of each context by their capacities.
    std::map<CUcontext, std::multimap<u32, Slot>> free_slots_;
    // The kept tables of each context for the kernels of graph launches.
    std::map<CUcontext, std::vector<Slot>> free_tables_;
    size_t free_bytes_ = 0;
    std::map<CUdevice, size_t> pending_bytes_;
    std::map<CUdevice, size_t> pinned_limits_;
    size_t pinned_limit_ = kPinnedBytes;
    std::map<CUdevice, u64> stalled_exits_;
    std::map<LaunchShape, Overflow> overflows_;
    u64 largest_capacity_ = settings_.largest_capacity;
    u64 larger_bytes_ = 0;
    std::map<CUdevice, std::string> device_facts_;
    std::map<std::string, bool> filter_matches_;
    std::map<std::thread::id, GraphLaunch> graph_launches_;
    // Kernels of one name in two modules, as a JIT compiler such as XLA makes them, count apart.
    std::map<std::pair<CUmodule, std::string>, u64> kernel_launches_;
    std::set<std::string> kernel_names_;
    std::string allocation_error_;
    std::vector<std::string> unfinished_;
    u64 unfinished_at_exit_ = 0;
    u64 unfinished_at_context_end_ = 0;
    LaunchCounts counts_;
    // The record buffers pinned so far, which a buffer given back for reuse keeps low.
    u64 pinned_slots_ = 0;
    size_t pinned_bytes_ = 0;
    size_t most_pinned_bytes_ = 0;
    int next_module_ = 0;
    u64 next_launch_ = 0;
};

Recorder* active_recorder = nullptr;

void FinishRecording() {
    if (active_recorder != nullptr && !in_recorder) {
        RecorderScope scope;
        active_recorder->OnExit();
    }
}

void PrepareFork() {
    if (active_recorder != nullptr) {
        active_recorder->BeforeFork();
    }
}

void ResumeParent() {
    if (active_recorder != nullptr) {
        active_recorder->AfterForkInParent();
    }
}

void StartChild() {
    if (active_recorder != nullptr) {
        active_recorder->AfterForkInChild();
    }
}

// The launch calls whose parameters begin with the function.
constexpr Sanitizer_CallbackId kLaunchCalls[] = {
    SANITIZER_CBID_DRIVER_API_cuLaunch,
    SANITIZER_CBID_DRIVER_API_cuLaunchGrid,
    SANITIZER_CBID_DRIVER_API_cuLaunchGridAsync,
    SANITIZER_CBID_DRIVER_API_cuLaunchKernel,
    SANITIZER_CBID_DRIVER_API_cuLaunchKernel_ptsz,
    SANITIZER_CBID_DRIVER_API_cuLaunchCooperativeKernel,
    SANITIZER_CBID_DRIVER_API_cuLaunchCooperativeKernel_ptsz,
};
// The parameters of these calls begin with a configuration, before the function. The header of
// the Sanitizer that declares them does not compile outside the driver.
struct LaunchWithConfig {
    const void* config;
    CUfunction function;
};
constexpr Sanitizer_CallbackId kLaunchCallsWithConfig[] = {
    SANITIZER_CBID_DRIVER_API_cuLaunchKernelEx,
    SANITIZER_CBID_DRIVER_API_cuLaunchKernelEx_ptsz,
};
// The calls that launch kernels, now or later, without naming the function of each.
constexpr Sanitizer_CallbackId kGraphCalls[] = {
    SANITIZER_CBID_DRIVER_API_cuGraphInstantiate,
    SANITIZER_CBID_DRIVER_API_cuGraphInstantiate_v2,
    SANITIZER_CBID_DRIVER_API_cuGraphInstantiateWithFlags,
    SANITIZER_CBID_DRIVER_API_cuGraphInstantiateWithParams,
    SANITIZER_CBID_DRIVER_API_cuGraphInstantiateWithParams_ptsz,
    SANITIZER_CBID_DRIVER_API_cuLaunchCooperativeKernelMultiDevice,
};

template <size_t Count>
bool Among(Sanitizer_CallbackId cbid, const Sanitizer_CallbackId (&calls)[Count]) {
    return std::find(std::begin(calls), std::end(calls), cbid) != std::end(calls);
}

void OnDriverCall(Recorder& recorder, Sanitizer_CallbackId cbid, const Sanitizer_CallbackData& data) {
    if (Among(cbid, kGraphCalls)) {
        if (data.callbackSite == SANITIZER_API_ENTER) {
            recorder.KeepPatches();
        }
    } else if (data.callbackSite == SANITIZER_API_EXIT) {
        recorder.OnLaunchCallEnd();
    } else if (Among(cbid, kLaunchCallsWithConfig)) {
        recorder.OnLaunchCall(data.context, static_cast<const LaunchWithConfig*>(data.functionParams)->function);
    } else {
        recorder.OnLaunchCall(data.context, *static_cast<const CUfunction*>(data.functionParams));
    }
}

void OnSanitizerEvent(void* userdata, Sanitizer_CallbackDomain domain, Sanitizer_CallbackId cbid,
                      const void* cbdata) {
    auto* recorder = static_cast<Recorder*>(userdata);
    if (in_recorder || !recorder->Active()) {
        return;
    }
    RecorderScope scope;
    if (domain == SANITIZER_CB_DOMAIN_DRIVER_API) {
        OnDriverCall(*recorder, cbid, *static_cast<const Sanitizer_CallbackData*>(cbdata));
    } else if (domain == SANITIZER_CB_DOMAIN_RESOURCE && cbid == SANITIZER_CBID_RESOURCE_MODULE_LOADED) {
        recorder->OnModuleLoaded(*static_cast<const Sanitizer_ResourceModuleData*>(cbdata));
    } else if (domain == SANITIZER_CB_DOMAIN_RESOURCE && cbid == SANITIZER_CBID_RESOURCE_MODULE_UNLOAD_STARTING) {
        recorder->OnModuleUnloaded(static_cast<const Sanitizer_ResourceModuleData*>(cbdata)->module);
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
    } else if (domain == SANITIZER_CB_DOMAIN_GRAPHS && cbid == SANITIZER_CBID_GRAPHS_LAUNCH_END) {
        if (!static_cast<const Sanitizer_GraphLaunchData*>(cbdata)->isGraphUpload) {
            recorder->OnGraphLaunchEnd();
        }
    } else if (domain == SANITIZER_CB_DOMAIN_GRAPHS && cbid == SANITIZER_CBID_GRAPHS_NODE_LAUNCH_BEGIN) {
        const auto& node = *static_cast<const Sanitizer_GraphNodeLaunchData*>(cbdata);
        // A sync of the stream that launched the graph waits for its kernels.
        if (node.nodeType == CU_GRAPH_NODE_TYPE_KERNEL && !node.isGraphUpload) {
            recorder->OnLaunchBegin(node.launchData, node.launchData.apiContext, node.launchData.hApiStream, true);
        } else if (node.nodeType == CU_GRAPH_NODE_TYPE_CONDITIONAL && !node.isGraphUpload) {
            recorder->OnConditionalNode();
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
    } else if (domain == SANITIZER_CB_DOMAIN_EVENTS) {
        const auto& data = *static_cast<const Sanitizer_EventData*>(cbdata);
        if (cbid == SANITIZER_CBID_EVENTS_RECORD) {
            recorder->OnEventRecorded(data.event, data.context, data.hStream);
        } else if (cbid == SANITIZER_CBID_EVENTS_SYNCHRONIZE) {
            recorder->OnEventSynchronized(data.event, data.context);
        } else if (cbid == SANITIZER_CBID_EVENTS_DESTROYED) {
            recorder->OnEventDestroyed(data.event);
        }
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
    if (pthread_atfork(PrepareFork, ResumeParent, StartChild) != 0) {
        Warn("cannot register the fork handlers. A forked child may then wait on the recorder at its exit");
    }
    Sanitizer_SubscriberHandle handle;
    if (!SanitizerSucceeded(sanitizerSubscribe(&handle, OnSanitizerEvent, recorder), "subscribing to callbacks")) {
        return 1;
    }
    static const std::pair<Sanitizer_CallbackDomain, const char*> kDomains[] = {
        {SANITIZER_CB_DOMAIN_RESOURCE, "resource"}, {SANITIZER_CB_DOMAIN_LAUNCH, "launch"},
        {SANITIZER_CB_DOMAIN_SYNCHRONIZE, "synchronize"}, {SANITIZER_CB_DOMAIN_MEMCPY, "copy"},
        {SANITIZER_CB_DOMAIN_GRAPHS, "graph"}, {SANITIZER_CB_DOMAIN_EVENTS, "event"},
    };
    for (const auto& [domain, name] : kDomains) {
        SanitizerSucceeded(sanitizerEnableDomain(1, handle, domain), std::string("enabling ") + name + " callbacks");
    }
    const auto enable = [&](const auto& calls) {
        for (const Sanitizer_CallbackId cbid : calls) {
            SanitizerSucceeded(sanitizerEnableCallback(1, handle, SANITIZER_CB_DOMAIN_DRIVER_API, cbid),
                               "enabling driver callbacks");
        }
    };
    enable(kLaunchCalls);
    enable(kLaunchCallsWithConfig);
    enable(kGraphCalls);
    return 0;
}

// LD_PRELOAD runs this initializer before main, as in the MemoryTracker sample of NVIDIA.
[[maybe_unused]] const int started = StartRecording();

}  // namespace
