from lanescope.tpu import chips


def test_the_chip_table_holds_the_physical_vmem_and_the_tensor_cores():
    table = {
        name: (chip.vmem_limit // chips.MIB, chip.physical_vmem // chips.MIB, chip.tensor_cores)
        for name, chip in chips.CHIPS.items()
    }

    assert table == {
        "v4": (16, 16, 2),
        "v5e": (16, 128, 1),
        "v5p": (16, 64, 2),
        "v6e": (32, 128, 1),
        "tpu7x": (32, 64, 2),
    }


def test_only_v5p_joins_its_two_cores_into_one_device():
    assert [name for name, chip in chips.CHIPS.items() if chip.megacore] == ["v5p"]
