import dataclasses

MIB = 2**20


@dataclasses.dataclass(frozen=True)
class Chip:
    """A TPU generation that the TPU compiler builds for on a machine without the chip."""

    name: str
    topology: str
    vmem_limit: int
    physical_vmem: int
    tensor_cores: int
    megacore: bool = False


# The default scoped VMEM limits are those that the overflow errors of libtpu 0.0.53 state.
# The physical VMEM per TensorCore is the memory size of the overflow errors of libtpu 0.0.55.
# libtpu 0.0.55 cannot estimate the cycles of v4, whose DMA latency model it lacks.
CHIPS = {
    chip.name: chip
    for chip in (
        Chip("v5e", "v5e:1x1", 16 * MIB, 128 * MIB, 1),
        Chip("v5p", "v5p:1x1x1", 16 * MIB, 64 * MIB, 2, megacore=True),
        Chip("v6e", "v6e:1x1", 32 * MIB, 128 * MIB, 1),
        Chip("tpu7x", "tpu7x:1x1x1", 32 * MIB, 64 * MIB, 2),
    )
}
DEFAULT_CHIP = "v5e"
