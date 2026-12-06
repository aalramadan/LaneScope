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

}  // namespace lanescope
