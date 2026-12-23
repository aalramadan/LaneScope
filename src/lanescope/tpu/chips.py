import dataclasses

MIB = 2**20


@dataclasses.dataclass(frozen=True)
class Chip:
    """A TPU generation that the TPU compiler builds for on a machine without the chip."""

    name: str
    topology: str
    vmem_limit: int


# The default scoped VMEM limits are those that the overflow errors of libtpu 0.0.53 state.
CHIPS = {
    chip.name: chip
    for chip in (
        Chip("v4", "v4:1x1x1", 16 * MIB),
        Chip("v5e", "v5e:1x1", 16 * MIB),
        Chip("v5p", "v5p:1x1x1", 16 * MIB),
        Chip("v6e", "v6e:1x1", 32 * MIB),
        Chip("tpu7x", "tpu7x:1x1x1", 32 * MIB),
    )
}
DEFAULT_CHIP = "v5e"
