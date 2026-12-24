import shutil
import subprocess

import pytest

from lanescope.cuda import nvrtc, toolchain
from lanescope.recorder import build

TOOLS = toolchain.find_toolchain()
needs_compiler = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ is needed")
# The recorder reads the cubin of each module through this function of cubin.h.
PROGRAM = r"""
#include "cubin.h"

#include <fstream>
#include <iterator>
#include <vector>

int main(int argc, char** argv) {
    std::ifstream file(argv[1], std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)),
                                  std::istreambuf_iterator<char>());
    return lanescope::NamesFunction(bytes.data(), bytes.size(), argv[2]) ? 0 : 1;
}
"""
# The recorder matches --kernel against each kernel name through this function of cubin.h.
NAME_HOLDS = r"""
#include "cubin.h"

#include <fstream>
#include <sstream>

int main(int argc, char** argv) {
    std::ifstream file(argv[1]);
    std::stringstream name;
    name << file.rdbuf();
    return lanescope::NameHolds(name.str(), argv[2]) ? 0 : 1;
}
"""
# The mangled name of long_template_kernel<float, 0, 7919, ...> with 250 values, 2,402
# characters, which the stress program of the recorder launches.
LONG_TEMPLATE = (
    "_Z20long_template_kernelIfJ"
    + "".join(f"Li{7919 * index}E" for index in range(250))
    + "EEvPT_4PackIJXT0_EEE"
)
KERNELS = """
namespace at { namespace native {
template <int N> __global__ void vectorized_elementwise_kernel(float* out) { out[threadIdx.x] = N; }
template __global__ void vectorized_elementwise_kernel<4>(float*);
} }
extern "C" __global__ void read_tile(float* out) { out[threadIdx.x] = 1.0f; }
__device__ float launch_counter[4];
"""


@pytest.fixture(scope="module")
def names_function(tmp_path_factory):
    """Return a check of whether a function of a cubin has a name that holds a text."""
    folder = tmp_path_factory.mktemp("cubin")
    source = folder / "names_function.cpp"
    source.write_text(PROGRAM)
    program = folder / "names_function"
    command = ["g++", "-std=c++17", f"-I{build.RECORDER_DIR}", str(source), "-o", str(program)]
    subprocess.run(command, check=True)

    def names(data: bytes, text: str) -> bool:
        cubin = folder / "module.cubin"
        cubin.write_bytes(data)
        return subprocess.run([str(program), str(cubin), text], check=False).returncode == 0

    return names


@needs_compiler
@pytest.mark.skipif(TOOLS.nvrtc is None, reason="NVRTC is needed")
def test_a_kernel_matches_by_any_part_of_its_mangled_name(names_function):
    assert TOOLS.nvrtc is not None
    cubin = nvrtc.compile_cuda(
        KERNELS, "kernels.cu", ["--gpu-architecture=sm_89"], TOOLS.nvrtc
    ).cubin
    assert cubin is not None
    assert names_function(cubin, "vectorized_elementwise")
    assert names_function(cubin, "read_tile")
    assert not names_function(cubin, "absent_kernel")
    # A variable is no function, even where its name sits in the cubin.
    assert b"launch_counter" in cubin
    assert not names_function(cubin, "launch_counter")
    assert names_function(cubin[: len(cubin) // 2], "absent_kernel")


@needs_compiler
@pytest.mark.parametrize("data", [b"", b"\x7fELF\x02" + bytes(64), b"no cubin" * 16])
def test_a_file_that_is_no_cubin_keeps_its_module_patched(names_function, data):
    assert names_function(data, "any_kernel")


@needs_compiler
@pytest.mark.skipif(TOOLS.nvrtc is None, reason="NVRTC is needed")
def test_a_kernel_matches_by_any_part_of_its_cpp_name(names_function):
    assert TOOLS.nvrtc is not None
    cubin = nvrtc.compile_cuda(
        KERNELS, "kernels.cu", ["--gpu-architecture=sm_89"], TOOLS.nvrtc
    ).cubin
    assert cubin is not None
    assert names_function(cubin, "at::native::vectorized_elementwise_kernel<4>(float*)")
    assert not names_function(cubin, "vectorized_elementwise_kernel<8>")


@needs_compiler
@pytest.mark.skipif(shutil.which("c++filt") is None, reason="c++filt reads the long name")
def test_a_kernel_with_a_name_of_thousands_of_characters_matches_by_its_cpp_name(tmp_path):
    source = tmp_path / "name_holds.cpp"
    source.write_text(NAME_HOLDS)
    program = tmp_path / "name_holds"
    command = ["g++", "-std=c++17", f"-I{build.RECORDER_DIR}", str(source), "-o", str(program)]
    subprocess.run(command, check=True)
    name = tmp_path / "name.txt"
    name.write_text(LONG_TEMPLATE)
    assert len(LONG_TEMPLATE) == 2_402

    def holds(text: str, **options) -> bool:
        return (
            subprocess.run([str(program), str(name), text], check=False, **options).returncode == 0
        )

    assert holds("long_template_kernel<float")
    assert not holds("long_template_kernel<double")
    # Without a demangler, the name matches by its mangled form alone.
    assert not holds("long_template_kernel<float", env={"PATH": str(tmp_path)})
    assert holds("long_template_kernelIf", env={"PATH": str(tmp_path)})
