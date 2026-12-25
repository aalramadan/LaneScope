#include "record.h"

using namespace lanescope;

namespace {

// Return values and access flags of the Sanitizer patching API (sanitizer_patching.h).
enum PatchResult : int { kPatchSuccess = 0 };
constexpr u32 kFlagRead = 0x1;
constexpr u32 kFlagWrite = 0x2;
constexpr u32 kFlagPrefetch = 0x8;

__device__ u64 linear_cta() {
    return blockIdx.x + static_cast<u64>(gridDim.x) * (blockIdx.y + static_cast<u64>(gridDim.y) * blockIdx.z);
}

__device__ u32 linear_thread() {
    return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
}

// The header marks an atomic by both flags, or by a write that comes without its value.
__device__ u8 kind_of(u32 flags, bool value_known) {
    const bool reads = flags & kFlagRead;
    const bool writes = flags & kFlagWrite;
    if (writes && (reads || !value_known)) {
        return kAtomic;
    }
    return writes ? kStore : kLoad;
}

// The table of a graph launch, or null for a launch outside graphs.
__device__ __forceinline__ GraphTable* table_of(void* userdata) {
    const u64 address = reinterpret_cast<u64>(userdata);
    return address & kGraphTableTag ? reinterpret_cast<GraphTable*>(address - kGraphTableTag) : nullptr;
}

__device__ __noinline__ GraphNode* find_graph_node(GraphTable* table) {
    u64 grid;
    asm("mov.u64 %0, %%gridid;" : "=l"(grid));
    GraphNode* node = &table->nodes[graph_place(*table, grid)];
    return node->grid != 0 ? node : nullptr;
}

template <int Site>
__device__ __noinline__ PatchResult store_access_record(LaunchHeader* buffer, GraphTable* table, u64 cta,
                                                       u64 pc, u64 address, u32 width, u8 space, u8 kind);

// Most calls record nothing. These tests stay inline, while the store runs as a call of its
// own, since a patch saves every register it uses even where it returns at once. Each call
// site has a store of its own: lanes that reach two sites at once would otherwise meet in
// one store and fill one record together.
template <int Site>
__device__ __forceinline__ PatchResult record_in_cta_window(void* userdata, u64 pc, u64 address,
                                                            u32 width, u8 space, u8 kind) {
    GraphTable* table = table_of(userdata);
    LaunchHeader* buffer = static_cast<LaunchHeader*>(userdata);
    if (table != nullptr) {
        buffer = reinterpret_cast<LaunchHeader*>(find_graph_node(table));
    }
    if (buffer == nullptr) {
        return kPatchSuccess;
    }
    // Every thread of a warp sees the same CTA, so the warp leaves together.
    const u64 cta = linear_cta();
    if (cta - buffer->cta_first >= buffer->cta_count) {
        return kPatchSuccess;
    }
    return store_access_record<Site>(buffer, table, cta, pc, address, width, space, kind);
}

template <int Site>
__device__ __noinline__ PatchResult store_access_record(LaunchHeader* buffer, GraphTable* table, u64 cta,
                                                       u64 pc, u64 address, u32 width, u8 space, u8 kind) {
#if __CUDA_ARCH__ >= 700
    // Lanes of two instructions that meet in this store split by PC, so a record never holds
    // the lanes of another instruction.
    const u32 mask = __match_any_sync(__activemask(), pc);
#else
    const u32 mask = __activemask();
#endif
    const u32 thread = linear_thread();
    const u32 lane = thread % kWarpSize;
    const u32 leader = __ffs(mask) - 1;
    u64 slot = 0;
    if (lane == leader) {
        slot = atomicAdd(&buffer->taken, 1ull);
    }
    slot = __shfl_sync(mask, slot, leader);
    if (slot >= buffer->capacity) {
        return kPatchSuccess;
    }
    Record* records = buffer->records;
    u32 warp = thread / kWarpSize;
    if (table != nullptr) {
        if (lane == leader) {
            slot = atomicAdd(&table->taken, 1ull);
        }
        slot = __shfl_sync(mask, slot, leader);
        const RecordPool& pool = table->pool;
        if (slot >= static_cast<u64>(pool.segments) * pool.segment_records) {
            return kPatchSuccess;
        }
        records = pool.segment[static_cast<u32>(slot) / pool.segment_records];
        slot = static_cast<u32>(slot) % pool.segment_records;
        warp |= static_cast<u32>(reinterpret_cast<GraphNode*>(buffer) - table->nodes) << kWarpBits;
    }
    Record& out = records[slot];
    out.addr[lane] = address;
    if (lane == leader) {
        out.pc = pc;
        out.cta = static_cast<u32>(cta);
        out.warp = warp;
        out.mask = mask;
        out.width = static_cast<u16>(width);
        out.space = space;
        out.kind = kind;
    }
    return kPatchSuccess;
}

}  // namespace

extern "C" __device__ __noinline__ PatchResult LaneScopeGlobalAccess(
    void* userdata, u64 pc, void* ptr, u32 accessSize, u32 flags, const void* data) {
    if (flags & kFlagPrefetch) {
        return kPatchSuccess;
    }
    const u8 kind = kind_of(flags, data != nullptr);
    return record_in_cta_window<0>(userdata, pc, reinterpret_cast<u64>(ptr), accessSize, kGlobal,
                                   kind);
}

extern "C" __device__ __noinline__ PatchResult LaneScopeSharedAccess(
    void* userdata, u64 pc, void* ptr, u32 accessSize, u32 flags, const void* data) {
    // For shared memory, ptr holds the offset within the shared window.
    const u8 kind = kind_of(flags, data != nullptr);
    return record_in_cta_window<1>(userdata, pc, reinterpret_cast<u64>(ptr), accessSize, kShared,
                                   kind);
}

// A cp.async copy reads global memory and writes shared memory at one PC, so it gives
// one record per side. A null source marks a copy that only fills zeros. Such a lane skips
// the global record and then waits for the others, since every lane writes shared memory
// in one access.
extern "C" __device__ __noinline__ PatchResult LaneScopeMemcpyAsync(
    void* userdata, u64 pc, void* src, u32 dst, u32 accessSize) {
    const u32 lanes = __activemask();
    if (src != nullptr) {
        record_in_cta_window<2>(userdata, pc, reinterpret_cast<u64>(src), accessSize, kGlobal,
                                kLoad);
    }
    __syncwarp(lanes);
    return record_in_cta_window<3>(userdata, pc, dst, accessSize, kShared, kStore);
}

// ldmatrix and stmatrix give each lane the offset of one 16-byte row in the shared window.
// The SASS opcode of the instruction tells how many 8x8 matrices the warp moves.
extern "C" __device__ __noinline__ PatchResult LaneScopeMatrixAccess(
    void* userdata, u64 pc, u32 address, u32 accessSize, u32 flags, u32 /*count*/,
    const void* data) {
    const u8 kind = kind_of(flags, data != nullptr);
    return record_in_cta_window<4>(userdata, pc, address, accessSize, kShared, kind);
}

// Every thread of the grid counts its exit after its records. The host sees the exits of each
// 64th part of the threads, which tell it that the launch still runs, and the last warp to exit
// gives it the records taken and then every exit, which tell it that the launch has finished.
extern "C" __device__ __noinline__ PatchResult LaneScopeBlockExit(void* userdata, u64 /*pc*/) {
    const u64 threads = static_cast<u64>(gridDim.x) * gridDim.y * gridDim.z * blockDim.x * blockDim.y *
                        blockDim.z;
    LaunchHeader* buffer = static_cast<LaunchHeader*>(userdata);
    if (GraphTable* table = table_of(userdata)) {
        GraphNode* node = find_graph_node(table);
        // A grid of another size than its node says is no launch of the node.
        buffer = node != nullptr && node->threads == threads ? &node->header : nullptr;
    }
    if (buffer == nullptr) {
        return kPatchSuccess;
    }
    // The records of this warp reach the host before its exit counts.
    __threadfence_system();
    const u32 mask = __activemask();
    if (linear_thread() % kWarpSize == static_cast<u32>(__ffs(mask) - 1)) {
        const u64 part = threads / 64 + 1;
        const u64 lanes = __popc(mask);
        const u64 before = atomicAdd(&buffer->exits, lanes);
        const u64 after = before + lanes;
        if (after == threads) {
            buffer->counters->count = atomicAdd(&buffer->taken, 0ull);
            __threadfence_system();
            atomicMax(&buffer->counters->exited, threads);
        } else if (after / part != before / part) {
            atomicMax(&buffer->counters->exited, after);
        }
    }
    return kPatchSuccess;
}
