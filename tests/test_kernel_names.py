import dataclasses
import shutil
import subprocess
import sys

import pytest

from lanescope import kernel_names
from lanescope.cuda import toolchain

MERGE_SORT = (
    "void cub::CUB_300102_SM_750::detail::merge_sort::DeviceMergeSortBlockSortKernel<"
    "cub::CUB_300102_SM_750::detail::merge_sort::policy_hub<thrust::device_ptr<unsigned long> "
    ">::Policy600, thrust::device_ptr<unsigned long>, cub::NullType*, unsigned int, "
    "elem_less<int> >(thrust::device_ptr<unsigned long>, unsigned int, elem_less<int>)"
)
ELEMENTWISE = (
    "void at::native::(anonymous namespace)::vectorized_elementwise_kernel<4, "
    "at::native::FillFunctor<c10::BFloat16>, std::array<char*, 1ul> >(int, "
    "at::native::FillFunctor<c10::BFloat16>, std::array<char*, 1ul>)"
)


@pytest.mark.parametrize(
    ("name", "short"),
    [
        ("transpose(float const*, float*, int)", "transpose"),
        ("void kernel<4>(float*)", "kernel<4>"),
        ("histogram", "histogram"),
        (
            "lightning_indexer_kernel_mma<4, 32, 128, 64, GGML_TYPE_F16>",
            "lightning_indexer_kernel_mma<4, 32, 128, 64, GGML_TYPE_F16>",
        ),
        ("(anonymous namespace)::reduce_rows(float*, int)", "reduce_rows"),
        (MERGE_SORT, "DeviceMergeSortBlockSortKernel<…>"),
        (ELEMENTWISE, "vectorized_elementwise_kernel<4, …>"),
    ],
)
def test_short_names_drop_namespaces_return_types_parameters_and_long_arguments(name, short):
    assert kernel_names.short_name(name) == short


def test_a_short_name_still_too_long_ends_in_an_ellipsis():
    name = "k" * 100
    found = kernel_names.short_name(name)
    assert len(found) == kernel_names.SHORT_LENGTH
    assert found.endswith(kernel_names.ELLIPSIS)


def test_template_arguments_that_all_go_show_as_one_ellipsis():
    name = "kernel<" + ", ".join(f"ns::Type{index}<int>" for index in range(9)) + ">"
    assert kernel_names.short_name(name) == "kernel<…>"


@pytest.mark.skipif(shutil.which("c++filt") is None, reason="c++filt is needed")
def test_mangled_names_read_as_their_cpp_names_and_others_stay():
    found = kernel_names.readable(["_Z9transposePKfPfi", "histogram"])
    assert found == {
        "_Z9transposePKfPfi": "transpose(float const*, float*, int)",
        "histogram": "histogram",
    }


def test_mangled_names_stay_as_they_are_without_cpp_filt(monkeypatch):
    monkeypatch.setattr(kernel_names, "_readable", {})
    monkeypatch.setattr(kernel_names, "demangler", lambda: None)
    assert kernel_names.readable(["_Z6kernelILi4EEvPf"]) == {
        "_Z6kernelILi4EEvPf": "_Z6kernelILi4EEvPf"
    }


def test_a_failing_cpp_filt_leaves_the_names_as_they_are(monkeypatch):
    def fail(*args, **kwargs):
        raise subprocess.TimeoutExpired("c++filt", 30)

    monkeypatch.setattr(kernel_names, "_readable", {})
    monkeypatch.setattr(kernel_names, "demangler", lambda: "/usr/bin/c++filt")
    monkeypatch.setattr(kernel_names.subprocess, "run", fail)
    assert kernel_names.readable(["_Z1kv"]) == {"_Z1kv": "_Z1kv"}


@pytest.mark.parametrize(
    ("name", "template"),
    [
        (
            "void cub::detail::merge_sort::DeviceMergeSortBlockSortKernel<A, B>(C, D)",
            "cub::detail::merge_sort::DeviceMergeSortBlockSortKernel",
        ),
        (MERGE_SORT, "cub::CUB_300102_SM_750::detail::merge_sort::DeviceMergeSortBlockSortKernel"),
        (ELEMENTWISE, "at::native::(anonymous namespace)::vectorized_elementwise_kernel"),
        ("transpose(float const*, float*, int)", "transpose"),
        ("(anonymous namespace)::reduce_rows(float*, int)", "(anonymous namespace)::reduce_rows"),
        ("histogram", "histogram"),
        ("void ns::Outer<int>::kernel<float>(float*)", "ns::Outer::kernel"),
        (
            "void ns::launch<ns::run(int)::{lambda(int)#1}>(int, ns::run(int)::{lambda(int)#1})",
            "ns::launch",
        ),
        ("void ns::apply<&ns::Less::operator<, 4>(int)", "ns::apply"),
        ("void ns::apply<&ns::Shift::operator<<, 4>(int)", "ns::apply"),
        ("void ns::apply<&ns::Call::operator(), 4>(ns::Call)", "ns::apply"),
        ("void ns::apply<&ns::Pointer::operator->, 4>(ns::Pointer)", "ns::apply"),
        ("bool ns::operator< <int>(ns::V<int> const&, ns::V<int> const&)", "ns::operator<"),
        ("void ns::Functor::operator()(int)", "ns::Functor::operator()"),
        ("_Z6kernelILi4EEvPf", "_Z6kernelILi4EEvPf"),
    ],
)
def test_the_template_of_a_kernel_keeps_its_namespaces_and_drops_every_argument_list(
    name, template
):
    assert kernel_names.template_name(name) == template


@pytest.mark.parametrize("wrapper", ["Kernel", "Kernel2", "device_kernel"])
def test_each_instance_of_a_generic_kernel_of_cutlass_is_a_template_of_its_own(wrapper):
    name = f"void cutlass::{wrapper}<cutlass_80_tensorop_s1688gemm_64x64_nn>(Params)"
    expected = f"cutlass::{wrapper}<cutlass_80_tensorop_s1688gemm_64x64_nn>"
    assert kernel_names.template_name(name) == expected


def test_short_names_keep_the_plain_arguments_after_an_operator_argument():
    types = ", ".join(f"ns::T{index}<int>" for index in range(6))
    name = f"void ns::apply<4, &ns::Cmp::operator<, {types}, 8>(int)"
    assert kernel_names.short_name(name) == "apply<4, …, 8>"


def write_demangler(folder, name):
    """Write a demangler that marks each name it reads, as a stand-in for c++filt."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(
        f"#!{sys.executable}\nimport sys\nfor line in sys.stdin:\n"
        "    print('demangled ' + line.rstrip('\\n'))\n"
    )
    path.chmod(0o755)
    return path


def no_cuda_tools():
    """Return a toolchain without any CUDA tool."""
    names = (
        "sanitizer_include", "sanitizer_lib", "cuda_include", "ptxas", "nvcc", "nvrtc", "ncu",
        "nvdisasm", "compiler",
    )  # fmt: skip
    return toolchain.Toolchain(**dict.fromkeys(names))


def test_a_name_with_a_line_break_leaves_the_other_names_demangled(tmp_path, monkeypatch):
    tool = write_demangler(tmp_path, "c++filt")
    monkeypatch.setattr(kernel_names, "_readable", {})
    monkeypatch.setenv("PATH", str(tmp_path))
    found = kernel_names.readable(["_Z4tileILi4EEvPf", "_Zbroken\nname", "_Z4tileILi8EEvPf"])
    assert found == {
        "_Z4tileILi4EEvPf": "demangled _Z4tileILi4EEvPf",
        "_Zbroken\nname": "_Zbroken\nname",
        "_Z4tileILi8EEvPf": "demangled _Z4tileILi8EEvPf",
    }
    assert tool.is_file()


@pytest.mark.parametrize("name", ["cu++filt", "llvm-cxxfilt"])
def test_names_demangle_with_cu_filt_or_llvm_cxxfilt_on_the_path_without_cpp_filt(
    tmp_path, monkeypatch, name
):
    write_demangler(tmp_path, name)
    monkeypatch.setattr(kernel_names, "_readable", {})
    monkeypatch.setenv("PATH", str(tmp_path))
    assert kernel_names.demangler(no_cuda_tools()) == tmp_path / name
    assert kernel_names.readable(["_Z1kv"]) == {"_Z1kv": "demangled _Z1kv"}


def test_names_demangle_with_the_cu_filt_beside_the_cuda_compiler(tmp_path, monkeypatch):
    bin_folder = tmp_path / "cuda" / "bin"
    tool = write_demangler(bin_folder, "cu++filt")
    (bin_folder / "ptxas").write_text("")
    tools = dataclasses.replace(no_cuda_tools(), ptxas=bin_folder / "ptxas")
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert kernel_names.demangler(tools) == tool
    assert kernel_names.demangler(no_cuda_tools()) is None


@pytest.mark.parametrize(
    ("names", "shown"),
    [
        (
            ["void ns::a::k<int>(int*)", "void ns::b::k<int>(int*)", "void h<int>(int*)"],
            ["a::k<int>", "b::k<int>", "h<int>"],
        ),
        (["x::a::k(int*)", "y::a::k(int*)"], ["x::a::k", "y::a::k"]),
        (["k(int*)", "a::k(int*)"], ["k", "a::k"]),
        (["k(int*)", "k(float*)"], ["k", "k"]),
    ],
)
def test_short_names_that_would_read_the_same_keep_the_namespaces_that_tell_them_apart(
    names, shown
):
    found = kernel_names.distinct_short_names(names)
    assert [found[name] for name in names] == shown


@pytest.mark.skipif(shutil.which("c++filt") is None, reason="c++filt is needed")
def test_a_kernel_with_200_template_arguments_reads_as_its_cpp_name(monkeypatch):
    monkeypatch.setattr(kernel_names, "_readable", {})
    arguments = "".join(f"Li{value}E" for value in range(200))
    name = f"_Z20long_template_kernelIfJ{arguments}EEvPT_"
    shown = kernel_names.readable([name])[name]
    assert shown.startswith("void long_template_kernel<float, 0, 1, 2,")
    assert shown.endswith(", 198, 199>(float*)")


def test_a_demangler_that_rejects_the_recursion_option_still_demangles(tmp_path, monkeypatch):
    path = tmp_path / "cu++filt"
    path.write_text(
        f"#!{sys.executable}\nimport sys\nif sys.argv[1:]:\n    sys.exit(1)\n"
        "for line in sys.stdin:\n    print('demangled ' + line.rstrip('\\n'))\n"
    )
    path.chmod(0o755)
    monkeypatch.setattr(kernel_names, "_readable", {})
    monkeypatch.setattr(kernel_names, "demangler", lambda: path)
    assert kernel_names.readable(["_Z1kv"]) == {"_Z1kv": "demangled _Z1kv"}


@pytest.mark.parametrize(
    ("names", "others", "text"),
    [
        (["void app::gemm<128>(float*)"], [], "gemm"),
        (["transpose"], ["transpose_padded"], "transpose"),
        (["void sort<4>(float*)"], ["sort_pairs(float*)"], "sort<"),
        (["sort(float*)"], ["sort_pairs(float*)"], "sort("),
        (["void a::sort<4>(int*)"], ["void b::sort<4>(int*)"], "a::sort"),
        (["void f<4, X>(int*)"], ["void f<8, X>(int*)"], "f<4, X>"),
        (["void f<4>(int*)", "void f<8>(int*)"], ["void g<4>(int*)"], "f"),
        (["void f(int*)"], ["void f(char*)"], "void f(int*)"),
        (["_Z4gemmPf"], [], "_Z4gemmPf"),
    ],
)
def test_the_filter_text_of_a_kernel_is_short_and_tells_it_from_the_others(names, others, text):
    assert kernel_names.filter_text(names, [*names, *others]) == text
    assert all(text in name for name in names)
