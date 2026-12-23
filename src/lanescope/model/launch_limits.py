import dataclasses
import enum
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, TypeGuard

import numpy as np

from lanescope.trace import WARP_SIZE, Space, Trace

# NVIDIA's occupancy calculator allocates shared memory in 128-byte units from compute
# capability 8.0 on and in 256-byte units before.
ALLOCATION_UNIT = 128
OLDER_ALLOCATION_UNIT = 256
ALLOCATION_UNIT_MAJOR = 8
_REQUIRED_KEYS = (
    "shared_bytes_per_sm",
    "shared_bytes_per_block",
    "shared_bytes_per_block_optin",
    "reserved_shared_bytes_per_block",
    "threads_per_sm",
    "blocks_per_sm",
)
_OPTIONAL_KEYS = ("registers_per_sm", "sm_count")
# Measured with Nsight Compute on sm_120: a warp takes registers in units of 256, and each of
# the four sub-partitions of an SM holds whole warps in a quarter of the registers.
REGISTER_UNIT = 256
SUB_PARTITIONS = 4


class SharedLimit(enum.StrEnum):
    """The shared memory limit that a block stays under."""

    DEFAULT = "default"
    OPTIN = "opt-in"
    BEYOND = "beyond the opt-in"


class Outcome(enum.StrEnum):
    """What a layout change that adds shared memory does to the launch of a kernel."""

    SAME_LAUNCH = "same launch"
    FITS = "fits"
    FEWER_BLOCKS = "fewer blocks"
    OVER_LIMIT = "over the limit"


@dataclasses.dataclass(frozen=True)
class DeviceLimits:
    """The shared memory, thread, and block limits of the GPU that recorded a trace."""

    arch: str
    shared_bytes_per_sm: int
    shared_bytes_per_block: int
    shared_bytes_per_block_optin: int
    reserved_shared_bytes_per_block: int
    threads_per_sm: int
    blocks_per_sm: int
    registers_per_sm: int | None = None
    sm_count: int | None = None

    @property
    def allocation_unit(self) -> int:
        """Return the bytes to which the shared memory of a block is rounded up."""
        major = _major(self.arch)
        return ALLOCATION_UNIT if major >= ALLOCATION_UNIT_MAJOR else OLDER_ALLOCATION_UNIT


@dataclasses.dataclass(frozen=True)
class BlockShared:
    """The shared memory that a block of a recorded launch asks for, without the reserved bytes."""

    bytes: int
    lower_bound: bool


@dataclasses.dataclass(frozen=True)
class ResidentBlocks:
    """The thread blocks per SM that shared memory, threads, registers, and the device allow.

    The register limit is None without the register count of the kernel or of the SM. The
    driver limit is the occupancy that the driver gave the recorded launch, which also
    counts block barriers, and None where it allows as many blocks as the other limits.
    """

    by_shared: int
    by_threads: int
    by_device: int
    by_registers: int | None = None
    by_driver: int | None = None

    @property
    def blocks(self) -> int:
        """Return the blocks per SM that all the known limits allow together."""
        known = (
            self.by_shared, self.by_threads, self.by_device, self.by_registers, self.by_driver
        )  # fmt: skip
        return min(limit for limit in known if limit is not None)


@dataclasses.dataclass(frozen=True)
class LayoutVerdict:
    """What a layout change that adds shared memory to every block does to the launch."""

    bytes_before: int
    bytes_after: int
    lower_bound: bool
    blocks_before: ResidentBlocks
    blocks_after: ResidentBlocks
    limit_before: SharedLimit
    limit_after: SharedLimit
    shared_bytes_per_block: int
    shared_bytes_per_block_optin: int
    static_bytes: int | None = None
    dynamic_limit: int | None = None
    static_buffer: bool | None = None

    @property
    def passes_static_limit(self) -> bool:
        """Return whether the change grows a static array past what a block can declare."""
        return (
            self.static_buffer is True
            and self.static_bytes is not None
            and self.static_bytes + self.bytes_after - self.bytes_before
            > self.shared_bytes_per_block
        )

    @property
    def passes_dynamic_limit(self) -> bool:
        """Return whether the change grows dynamic memory past the limit that the kernel set."""
        return (
            self.static_buffer is False
            and self.static_bytes is not None
            and self.dynamic_limit is not None
            and self.bytes_after - self.static_bytes > self.dynamic_limit
        )

    @property
    def limit_follows_launch(self) -> bool:
        """Return whether the program set the dynamic limit to the dynamic memory of the launch.

        Such a limit, unlike the default of the device, suggests a program that sets it with
        cudaFuncSetAttribute from the size of each launch, as gsplat does.
        """
        if self.lower_bound or self.static_bytes is None or self.dynamic_limit is None:
            return False
        default = self.shared_bytes_per_block - self.static_bytes
        launch = self.bytes_before - self.static_bytes
        return self.dynamic_limit == launch and self.dynamic_limit != default

    @property
    def upper_bound(self) -> bool:
        """Return whether the blocks per SM are an upper bound, without a register limit."""
        return self.lower_bound or self.blocks_before.by_registers is None

    @property
    def outcome(self) -> Outcome:
        """Return the outcome of the change for the launch."""
        if self.bytes_after == self.bytes_before:
            return Outcome.SAME_LAUNCH
        if self.limit_after is SharedLimit.BEYOND:
            return Outcome.OVER_LIMIT
        if self.static_buffer is None or self.static_bytes is None:
            if self.limit_before is SharedLimit.DEFAULT and self.limit_after is SharedLimit.OPTIN:
                return Outcome.OVER_LIMIT
        elif self.passes_static_limit or (
            self.passes_dynamic_limit and not self.limit_follows_launch
        ):
            return Outcome.OVER_LIMIT
        if self.blocks_after.blocks < self.blocks_before.blocks:
            return Outcome.FEWER_BLOCKS
        return Outcome.FITS

    @property
    def sentence(self) -> str:
        """Return one plain sentence on the change that a command can print."""
        least = "at least " if self.lower_bound else ""
        most = "at most " if self.upper_bound else ""
        before, after = self.blocks_before.blocks, self.blocks_after.blocks
        outcome = self.outcome
        if outcome is Outcome.SAME_LAUNCH:
            stays = "stays the same, at least" if self.lower_bound else "stays at"
            return (
                f"Shared memory per block {stays} {self.bytes_before:,} bytes; "
                f"the SM still holds {most}{_blocks(before)}."
            )
        grows = (
            f"Shared memory per block grows from {least}{self.bytes_before:,} "
            f"to {least}{self.bytes_after:,} bytes"
        )
        if self.limit_after is SharedLimit.BEYOND:
            return (
                f"{grows}, which passes the {_size(self.shared_bytes_per_block_optin)} that a "
                "block can get even with an opt-in; the kernel no longer launches."
            )
        held = f"holds {most}{_blocks(after)} in place of {before}"
        if after >= before:
            held = f"still holds {most}{_blocks(after)}"
        raised = f" With the raised limit, the SM {held}."
        # The size of dynamic shared memory comes from the launch, which the padding must grow.
        launch = (
            f" The launch must also ask for {self.bytes_after - self.bytes_before:,} more bytes "
            "of dynamic shared memory."
            if self.static_buffer is False
            else ""
        )
        if self.passes_static_limit:
            return (
                f"{grows}, which passes the {_size(self.shared_bytes_per_block)} that the static "
                "arrays of a block can take; the kernel must declare the array as extern "
                "__shared__ and raise its limit with cudaFuncSetAttribute and "
                f"cudaFuncAttributeMaxDynamicSharedMemorySize.{raised}"
            )
        if self.passes_dynamic_limit and not self.limit_follows_launch:
            return (
                f"{grows}, which passes the {self.dynamic_limit:,} bytes of dynamic shared memory "
                "that the kernel allows; the kernel must raise that limit with "
                f"cudaFuncSetAttribute and cudaFuncAttributeMaxDynamicSharedMemorySize.{raised}"
                f"{launch}"
            )
        if outcome is Outcome.OVER_LIMIT:
            return (
                f"{grows}, which passes the {_size(self.shared_bytes_per_block)} that a block "
                "gets without an opt-in; a static array that large does not compile, and dynamic "
                "shared memory needs cudaFuncSetAttribute with "
                f"cudaFuncAttributeMaxDynamicSharedMemorySize.{raised}"
            )
        call = (
            f" The program sets the dynamic shared memory limit of the kernel to the "
            f"{self.dynamic_limit:,} bytes of the launch with cudaFuncSetAttribute, and that "
            "call must ask for the new size."
            if self.passes_dynamic_limit
            else ""
        )
        if outcome is Outcome.FEWER_BLOCKS:
            return (
                f"{grows}; the SM holds {most}{_blocks(after)} in place of {before}.{call}{launch}"
            )
        return f"{grows}; the SM still holds {most}{_blocks(after)}.{call}{launch}"


def device_limits(metadata: Mapping[str, Any]) -> DeviceLimits | None:
    """Return the device limits in the metadata of a trace, or None when it lacks them."""
    device = metadata.get("device")
    arch = metadata.get("arch")
    if not isinstance(device, Mapping) or not isinstance(arch, str) or _major(arch) < 0:
        return None
    if not all(_count(device.get(key)) for key in _REQUIRED_KEYS):
        return None
    optional = {key: device[key] for key in _OPTIONAL_KEYS if _count(device.get(key))}
    return DeviceLimits(arch, *(device[key] for key in _REQUIRED_KEYS), **optional)


def block_threads(metadata: Mapping[str, Any]) -> int | None:
    """Return the threads of a block of the recorded launch, or None without a block size."""
    block = metadata.get("block")
    if not isinstance(block, list) or len(block) != 3 or not all(_count(v) and v for v in block):
        return None
    return math.prod(block)


def block_shared(
    trace: Trace, limits: DeviceLimits, launch_resources: Sequence[Mapping[str, Any]] = ()
) -> BlockShared:
    """Return the shared memory that a block of the recorded launch asks for.

    The launch resources that `lanescope time` measured for the kernel give the exact size
    when they hold one configuration for the block size of the trace. Otherwise the size is
    a lower bound: the larger of the static size and the highest shared byte the trace
    touches past the reserved bytes.
    """
    block = trace.metadata.get("block")
    sizes = {
        (resource.get("static_shared_bytes"), resource.get("dynamic_shared_bytes"))
        for resource in launch_resources
        if resource.get("block") == block
    }
    if len(sizes) == 1:
        static, dynamic = sizes.pop()
        if _count(static) and _count(dynamic):
            return BlockShared(static + dynamic, lower_bound=False)
    static = trace.metadata.get("static_shared_bytes")
    touched = _highest_shared_byte(trace) - limits.reserved_shared_bytes_per_block
    return BlockShared(max(static if _count(static) else 0, touched, 0), lower_bound=True)


def block_registers(trace: Trace, launch_resources: Sequence[Mapping[str, Any]] = ()) -> int | None:
    """Return the registers per thread of the recorded kernel, or None when nothing gives them.

    The launch resources that `lanescope time` measured give the count that the driver
    allocates when they hold one count for the block size of the trace. Otherwise the
    count that the compiler gives stands in, which the register unit of a warp rounds alike.
    """
    block = trace.metadata.get("block")
    counts = {
        resource.get("registers") for resource in launch_resources if resource.get("block") == block
    }
    if len(counts) == 1 and _count(found := counts.pop()):
        return found
    compiled = trace.metadata.get("compiled_registers")
    return compiled if _count(compiled) else None


def block_static_bytes(
    trace: Trace, launch_resources: Sequence[Mapping[str, Any]] = ()
) -> int | None:
    """Return the static shared memory of a block, from the launch resources or the trace."""
    block = trace.metadata.get("block")
    sizes = {
        resource.get("static_shared_bytes")
        for resource in launch_resources
        if resource.get("block") == block
    }
    if len(sizes) == 1 and _count(found := sizes.pop()):
        return found
    static = trace.metadata.get("static_shared_bytes")
    return static if _count(static) else None


def driver_blocks(metadata: Mapping[str, Any]) -> int | None:
    """Return the blocks per SM that the driver allowed the recorded launch, or None if unknown.

    The recorder asks the driver without dynamic shared memory, which the launch data of the
    sanitizer does not give, so the count holds every limit but that one.
    """
    found = metadata.get("max_active_blocks")
    return found if _count(found) and found > 0 else None


def dynamic_shared_limit(metadata: Mapping[str, Any]) -> int | None:
    """Return the dynamic shared memory that the kernel allows a block, or None if unknown."""
    found = metadata.get("max_dynamic_shared_bytes")
    return found if _count(found) else None


def charged_shared_bytes(request: int, limits: DeviceLimits) -> int:
    """Return the shared memory an SM sets aside for a block that asks for `request` bytes."""
    unit = limits.allocation_unit
    return -(-(request + limits.reserved_shared_bytes_per_block) // unit) * unit


def resident_blocks(
    threads: int,
    request: int,
    limits: DeviceLimits,
    registers: int | None = None,
    driver_blocks: int | None = None,
) -> ResidentBlocks:
    """Return the blocks per SM for a block of `threads` threads that asks for `request` bytes.

    `registers` is the register count of a thread, which the register limit needs.
    `driver_blocks` is the occupancy that the driver gave the launch, which counts only when
    it allows fewer blocks than the other limits.
    """
    charged = charged_shared_bytes(request, limits)
    by_shared = limits.shared_bytes_per_sm // charged if charged else limits.blocks_per_sm
    warps = -(-threads // WARP_SIZE)
    by_registers = None
    if registers is not None and limits.registers_per_sm is not None:
        by_registers = register_blocks(warps, registers, limits.registers_per_sm)
    found = ResidentBlocks(
        by_shared, limits.threads_per_sm // (warps * WARP_SIZE), limits.blocks_per_sm, by_registers
    )
    if driver_blocks is not None and driver_blocks < found.blocks:
        return dataclasses.replace(found, by_driver=driver_blocks)
    return found


def register_blocks(warps: int, registers: int, registers_per_sm: int) -> int:
    """Return the blocks of `warps` warps per SM that `registers` registers per thread allow."""
    per_warp = -(-max(registers, 1) * WARP_SIZE // REGISTER_UNIT) * REGISTER_UNIT
    return registers_per_sm // SUB_PARTITIONS // per_warp * SUB_PARTITIONS // warps


def shared_limit(request: int, limits: DeviceLimits) -> SharedLimit:
    """Return the limit that a block asking for `request` bytes of shared memory stays under."""
    if request <= limits.shared_bytes_per_block:
        return SharedLimit.DEFAULT
    if request <= limits.shared_bytes_per_block_optin:
        return SharedLimit.OPTIN
    return SharedLimit.BEYOND


def layout_verdict(
    shared: BlockShared,
    extra_bytes: int,
    threads: int,
    limits: DeviceLimits,
    registers: int | None = None,
    *,
    static_bytes: int | None = None,
    dynamic_limit: int | None = None,
    static_buffer: bool | None = None,
    driver_blocks: int | None = None,
) -> LayoutVerdict:
    """Return what adding `extra_bytes` of shared memory to every block does to the launch.

    `registers` is the register count of a thread, without which the blocks per SM are an
    upper bound. `static_bytes`, the dynamic shared memory limit that the kernel set, and
    whether the buffer is a static array judge a change past 48 KB; without them a change
    that passes 48 KB is over the limit. `driver_blocks` is the occupancy that the driver
    gave the recorded launch.
    """
    after = shared.bytes + extra_bytes
    return LayoutVerdict(
        bytes_before=shared.bytes,
        bytes_after=after,
        lower_bound=shared.lower_bound,
        blocks_before=resident_blocks(threads, shared.bytes, limits, registers, driver_blocks),
        blocks_after=resident_blocks(threads, after, limits, registers, driver_blocks),
        limit_before=shared_limit(shared.bytes, limits),
        limit_after=shared_limit(after, limits),
        shared_bytes_per_block=limits.shared_bytes_per_block,
        shared_bytes_per_block_optin=limits.shared_bytes_per_block_optin,
        static_bytes=static_bytes,
        dynamic_limit=dynamic_limit,
        static_buffer=static_buffer,
    )


def _major(arch: str) -> int:
    # The last digit of a name such as sm_75, sm_90a, or sm_120 is the minor version.
    digits = re.match(r"sm_(\d+)", arch)
    return int(digits[1]) // 10 if digits else -1


def _count(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _highest_shared_byte(trace: Trace) -> int:
    shared = trace.space == Space.SHARED
    if not shared.any():
        return 0
    ends = trace.addr[shared].astype(np.int64) + trace.width[shared].astype(np.int64)[:, None]
    return int(np.where(trace.active()[shared], ends, 0).max())


def _size(limit: int) -> str:
    return f"{limit // 1024} KB" if limit % 1024 == 0 else f"{limit:,} bytes"


def _blocks(count: int) -> str:
    return "1 block" if count == 1 else f"{count} blocks"
