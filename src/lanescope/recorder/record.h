#pragma once

namespace lanescope {

using u8 = unsigned char;
using u16 = unsigned short;
using u32 = unsigned int;
using u64 = unsigned long long;

constexpr u32 kWarpSize = 32;

enum : u8 { kShared = 0, kGlobal = 1 };
enum : u8 { kLoad = 0, kStore = 1, kAtomic = 2 };

// One warp-level execution of a memory instruction. Inactive lanes keep address 0.
struct Record {
    u64 pc;
    u64 addr[kWarpSize];
    u32 cta;
    u32 warp;
    u32 mask;
    u16 width;
    u8 space;
    u8 kind;
};
static_assert(sizeof(Record) == 280, "the importer expects 280-byte records");

// Counts of one launch, in pinned host memory just before its records. The patches count in
// device memory and copy here only the exits of each 64th part of the threads, and, from the
// last warp to exit, the records taken and then every exit. A launch whose exits here reach
// its threads therefore holds complete records.
struct Counters {
    u64 count;
    u64 exited;
};

// Header of one launch in device memory, which every patched access reads. The records live
// in pinned host memory, which the patches write through the same address. The records taken
// and the exits count here, since an atomic on device memory spares each access a trip over
// the bus.
struct LaunchHeader {
    u64 cta_first;
    u64 cta_count;
    Counters* counters;
    Record* records;
    u64 taken;
    u64 exits;
    u32 capacity;
    u32 reserved;
};
static_assert(sizeof(LaunchHeader) == 56, "the host copies a 56-byte header");

// The nodes of one graph launch on one stream all get the launch data of the last of them.
// They therefore share one table, in which each finds its header by the grid ID that the
// Sanitizer gives for the node. A pointer to a table has its lowest bit set.
constexpr u32 kGraphNodes = 4096;
constexpr u32 kPoolSegments = 256;
// The bits of the warp of a record that hold the warp. Those above hold the place of its node.
constexpr u32 kWarpBits = 16;
constexpr u64 kGraphTableTag = 1;

struct GraphNode {
    LaunchHeader header;
    Counters counters;
    // The grid ID plus one, or zero for a free place.
    u64 grid;
    u64 threads;
};
static_assert(sizeof(GraphNode) == 88, "the counters of a node follow its header");

// The record buffer that the nodes of a table share, in segments of one size.
struct RecordPool {
    u32 segments;
    u32 segment_records;
    Record* segment[kPoolSegments];
};

struct GraphTable {
    u64 taken;
    RecordPool pool;
    GraphNode nodes[kGraphNodes];
};

// Return the place of a grid in the table, or that of the free place where it belongs.
#ifdef __CUDACC__
__device__
#endif
inline u32 graph_place(const GraphTable& table, u64 grid) {
    u32 place = static_cast<u32>(grid) % kGraphNodes;
    while (table.nodes[place].grid != 0 && table.nodes[place].grid != grid + 1) {
        place = (place + 1) % kGraphNodes;
    }
    return place;
}

}  // namespace lanescope
