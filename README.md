<div align="center">

# LaneScope

**Find and fix shared-memory bank conflicts in CUDA kernels.**

[![Tests](https://github.com/aalramadan/LaneScope/actions/workflows/tests.yml/badge.svg)](https://github.com/aalramadan/LaneScope/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License GPL v3](https://img.shields.io/badge/license-GPL%20v3-blue)](LICENSE)
[![Live demo](https://img.shields.io/badge/demo-live-orange)](https://aalramadan.github.io/LaneScope/)

![LaneScope ranking the conflicts of the demo, explaining the bank conflict of a matrix transpose, showing its fix, and removing the conflicts of a matrix multiply tile with a swizzle](docs/demo.gif)

</div>

LaneScope records the memory accesses of a running CUDA program, shows which threads collide in shared memory, and ranks the padding or swizzle that removes each conflict. For Tensor Processing Units (TPUs), `lanescope tpu` reports the estimated cycles, spills, and memory use of a Pallas kernel on a machine without a TPU and ranks its block sizes.

## 🌐 Live Demo

Try LaneScope in your browser, with no install.

### 👉 [aalramadan.github.io/LaneScope](https://aalramadan.github.io/LaneScope/)

The demo opens on a summary that ranks the conflicts of the recordings below, largest first.

| Example | What it shows |
|---|---|
| Transpose | A shared tile read down its columns, a 32-way bank conflict that padding or a swizzle removes |
| Row sums | Threads that each read one 256-byte row of a shared tile, a conflict of the same kind |
| Column sums | Threads that each read one column of a column-major matrix in global memory, one sector per thread |
| Matmul tile | A tile copied with `cp.async` and read with `ldmatrix`, which needs the swizzle of CuTe |
| Histogram | Bins of a shared histogram that the input values pick, a conflict that no padding or swizzle removes |
| llama.cpp indexer | The conflicts LaneScope found in llama.cpp, before and after the fix that llama.cpp merged in [pull request #31803](https://github.com/ggml-org/llama.cpp/pull/31803) ([details](examples/llama.cpp)) |
| nvForest inference | The conflict LaneScope found in the inference kernel of nvForest, before and after the fix that nvForest merged in [pull request #296](https://github.com/rapidsai/nvforest/pull/296) ([details](examples/nvforest)) |

> [!NOTE]
> The page runs the whole analysis inside your browser. Recording your own program needs the local install below.

## ✨ Highlights

| Feature | Description |
|---|---|
| 📊 Run summary | Every kernel and source line of a recording, ranked by the extra passes it causes, with one row per kernel template |
| 🔬 Thread view | Every shared and global memory access, thread by thread, beside its source line, with its cost and its best fix in plain words |
| 📊 Nsight-matching counts | The wavefronts and sectors that Nsight Compute reports, computed from the recorded addresses |
| 🛠️ Fix search | Paddings, swizzles, and column layouts ranked by the conflicts each removes, each written as code, also for conflicts that follow the input values |
| 🚦 Launch check | For each fix, whether the kernel still launches with as many thread blocks per streaming multiprocessor (SM), from its shared memory, threads, and registers |
| ⚖️ Before and after | Two recordings side by side, with the passes and the time of each kernel before and after a fix |
| ⏱️ Kernel times | The time of each kernel in a run without the recorder, beside its conflicts |
| 🧮 TPU mode | The estimated cycles, spills, on-chip memory, and busiest source lines of a Pallas kernel for a TPU, compiled without a TPU, with its block sizes ranked |
| 🔌 No rebuild | Any CUDA program, including the Triton kernels that PyTorch compiles |
| 🖥️ Three interfaces | A browser GUI, a command line, and a Model Context Protocol (MCP) server for coding agents |
| 🎮 Tested GPUs | Counts checked against Nsight Compute on an RTX 4060 and an RTX 5070 Laptop GPU |

## ⚙️ How It Works

Shared memory is split into 32 banks. Threads of a warp that need the same bank take turns. Each extra turn costs the kernel one more pass.

1. **Record.** `lanescope record` runs your program under Compute Sanitizer and saves the address that each thread touches in memory.
2. **Count.** LaneScope maps each address to its bank and counts the extra passes of each line of your code.
3. **Fix.** `lanescope suggest` tries paddings, swizzles, and column layouts on the recorded addresses and ranks them by the passes they remove.
4. **Check.** `lanescope time` and `lanescope compare` measure the kernel before and after your fix.

## 📦 Installation

```bash
git clone https://github.com/aalramadan/LaneScope.git
cd LaneScope
pip install .                # analysis, command line, and GUI
pip install ".[gpu]"         # recording and timing on an NVIDIA GPU
pip install ".[gpu-cuda13]"  # the same with the CUDA 13 tools, as on RTX 50 GPUs
pip install ".[tpu]"         # the TPU mode, with JAX and the TPU compiler
```

> [!TIP]
> The analysis and the GUI run without a GPU. Only recording and timing need an NVIDIA GPU and `g++`. The `gpu` extra brings the CUDA tools that the two use, with no CUDA Toolkit to install. On a driver for CUDA 13 or later, as on RTX 50 GPUs, the `gpu-cuda13` extra brings the matching tools.

### 🐳 Docker

```bash
docker build -t lanescope .
docker run --rm -p 127.0.0.1:8765:8765 lanescope    # the demo at http://localhost:8765
```

A second image adds recording and timing on an NVIDIA GPU. It needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). The commands see the current folder as `/work`.

```bash
docker build -t lanescope-gpu --build-arg EXTRAS=gpu-cuda13 .    # EXTRAS=gpu for a driver of CUDA 12
docker run --rm --gpus all -v "$PWD:/work" lanescope-gpu record --out run1 -- ./my_app
docker run --rm -v "$PWD:/work" lanescope summary run1
```

The images hold Python and `g++` alone. A program that needs more libraries, such as PyTorch, needs an image that starts with `FROM lanescope-gpu` and installs these libraries.

## 🚀 Quick Start

```bash
lanescope gui --demo                          # opens http://localhost:8765 with the demo kernels
lanescope doctor                              # check that this machine can record
lanescope record --out run1 -- ./my_app       # record a CUDA program
lanescope summary run1                        # rank the lines of every launch by their conflicts
lanescope gui run1                            # explore the recording
lanescope suggest run1/trace-0.npz            # rank the fixes in the terminal
lanescope time run1                           # time each kernel without the recorder
lanescope compare before after                # compare two recordings, such as before and after a fix
```

## 📖 Usage

### 🔍 Find the Conflicts

`lanescope explain` lists the memory instructions of a trace, worst first. It counts shared-memory wavefronts, the passes that the access of a warp takes, and global-memory sectors, the 32-byte blocks that it moves.

```console
$ lanescope demo --out transpose.npz
$ lanescope explain transpose.npz
kernel transpose (synthetic), 512 warp-level accesses

pc       line  space  kind  width  requests  unit        achieved  ideal excessive
0x0120     10  shared load      4       128  wavefronts      4096    128      3968
0x00a0      5  global load      4       128  sectors          512    512         0
0x00b0      5  shared store     4       128  wavefronts       128    128         0
0x0130     10  global store     4       128  sectors          512    512         0
```

> [!IMPORTANT]
> The shared load at line 10 has a 32-way bank conflict. It takes 4,096 wavefronts, 32 times its ideal of 128.

### 🛠️ Fix Them

`lanescope suggest` ranks the layouts of each buffer by the conflicts each layout removes.

```console
$ lanescope suggest transpose.npz
fixes for the shared load at pc 0x120 of transpose, line 10
    out[(y + j) * n + x] = tile[threadIdx.x][threadIdx.y + j];
buffer 0x0+4096, the accesses of pc 0x120
code for 4-byte elements, T such as float; --element picks another size

1. XOR swizzle Swizzle<5,2,5> on byte offsets
   excessive wavefronts 3968 -> 0, 0 extra bytes
   index i of 4-byte elements: i ^ ((i >> 5) & 0x1f)
   __shared__ T tile[32][32];
   tile[r][c ^ (r & 0x1f)]

2. pad each 128-byte row by 4 bytes
   excessive wavefronts 3968 -> 0, 128 extra bytes
   index i of 4-byte elements: i + (i / 32) * 1
   __shared__ T tile[32][32 + 1];
...
```

Each fix comes with the index and the declaration that produce its layout. On float indices in place of byte offsets, `Swizzle<5,2,5>` is the CuTe `Swizzle<5, 0, 5>`.

For a recorded kernel, each fix also says what it costs at launch.

```text
   launch: Shared memory per block grows from 6,400 to 6,464 bytes; the SM still holds 4 blocks.
```

A padding makes its buffer larger. A larger buffer can lower the number of thread blocks that an SM holds or exceed the 48 KB of shared memory that a kernel gets without asking. LaneScope checks each fix against these limits with the shared memory, the threads, and the registers of the recorded launch. `lanescope suggest --same-launch` lists only the fixes that keep the launch as it is.

Some layouts move the parts of a wide access apart, such as a swizzle of 4-byte words under 16-byte loads. LaneScope counts such a layout with each wide plain load and store split into narrower accesses. The fix then names the accesses to split. `lanescope whatif` counts such a layout in the same way.

```text
   the change needs the accesses of pc 0x2e0 split into 4-byte accesses, since it moves their 4-byte parts apart
```

A split issues more instructions. Therefore, at equal counts, a layout that keeps every access whole ranks first. LaneScope never splits an ldmatrix, a cp.async, or an atomic. It also keeps the width of every access in a kernel whose instruction listing it could not read.

A buffer with more than 32,768 distinct accesses, such as the bins of a histogram, would take minutes to count under each of a thousand layouts. Therefore, LaneScope estimates each layout on a sample of 8,192 accesses and counts up to 48 of the best estimates in full. The output names the sample. Every count that it lists is exact. On the histogram kernel of CatBoost, with one million distinct accesses, the search takes 27 seconds in place of eight minutes.

### ⏺️ Record Your Own Program

Recording runs your program under LaneScope and saves the memory address of every thread at each memory access. The GUI and the other commands read these traces.

```bash
lanescope record --out run1 -- ./my_app --size 4096
lanescope record --out triton --kernel matmul_kernel -- python examples/triton_matmul.py
lanescope gui run1
```

> [!TIP]
> `--kernel` records only the kernels whose names contain the given text. A recording keeps the first 64 thread blocks of each launch. `--ctas` picks another range. `--launches` keeps only the first launches of each kernel. Kernels of one name in two modules count apart, such as the fused kernels that JAX compiles for each program. Compiling with `-lineinfo` adds source lines and is optional. For code inlined from a header, each instruction also names the header line that it comes from. A program that queues many launches without synchronizing gets every launch recorded, since each launch saves its records once its threads finish.

### 📊 Rank Every Launch

A real program launches many kernels. `lanescope summary` adds up the conflicts of every launch by kernel and by source line. The program `examples/conflict_kinds.py` runs a transpose, a histogram, a tree sum, and a scale, each with a different kind of conflict.

```console
$ lanescope record --out run1 -- python examples/conflict_kinds.py
...
$ lanescope summary run1
run1: 8 launches of 4 kernels
Shared memory: 59,563 passes where 10,576 would do. Bank conflicts add 48,987 of them (82.2%).

Kernels by extra passes
  extra passes  of kernel  launches  kernel
        31,744      93.9%         2  transpose
        15,563      67.0%         3  histogram
         1,680      70.0%         2  tree_sum
             0       0.0%         1  scale

Lines by extra passes
  extra passes   ratio  of kernel  launches  line                              kernel
        31,744   32.0x      93.9%         2  conflict_kinds.cu:27 load         transpose
        15,563    3.5x      67.0%         3  conflict_kinds.cu:8 atomic *      histogram
         1,120    4.2x      46.7%         2  conflict_kinds.cu:39 load         tree_sum
           560    4.2x      23.3%         2  conflict_kinds.cu:39 store        tree_sum

* The conflicts of this line follow the values that the kernel reads, such as the bins of a histogram. A layout change may remove a part of them, and lanescope suggest ranks each change on the recorded values with the warps whose conflicts it lowers.

Worst line: lanescope suggest run1/trace-3.npz --pc 0x1b0 ranks its fixes, and lanescope gui run1 opens it in the browser.
```

The column `of kernel` gives the extra passes of a line as a part of all the passes of its kernel. A fix of the line cuts the passes of the kernel by this part. A star marks a line whose banks follow the values that the kernel reads, such as the bins of a histogram. A layout change removes such conflicts in part at most. `lanescope suggest` ranks each change on the recorded values. `lanescope gui run1` opens on the same ranking. A click on a line opens the launch where the line wastes the most passes.

A program built on a template library, such as CUB, launches one kernel per template instance. The summary adds these instances up in one row per template. The generic kernels of CUTLASS, such as the GEMM kernels of cuBLAS, keep one row per instance, since each instance runs the code of another operator. `lanescope summary --instances` lists every instance, while a row of the GUI opens into its instances.

### ⚖️ Check a Fix

A fix counts only when its kernel runs faster. `lanescope time` runs each recorded program again without the recorder, which slows the kernels down, and stores the time of each kernel. Each program runs in the environment of the `lanescope time` call. A recorded kernel that runs in no round gets a warning, as for a library that builds its kernels only where it finds the CUDA toolkit. It takes five rounds by default, each round with every given recording once. `lanescope summary` then also shows the time of each kernel and its part of the kernel time of the run, while `lanescope compare` sets the passes and the median kernel times of two recordings side by side. In the example, `--width 4096` sets the side of the transposed matrix. The option `--padded` pads each row of the tile of the transpose by one float.

```console
$ lanescope record --out before -- python examples/conflict_kinds.py --width 4096
$ lanescope record --out after -- python examples/conflict_kinds.py --width 4096 --padded
$ lanescope time before after
...
$ lanescope compare before after
before: before, kernel times of 5 rounds
command: python examples/conflict_kinds.py --width 4096
Partial recording: the first 64 thread blocks of each launch (2 launches have up to 16,384). ...
after: after, kernel times of 5 rounds
command: python examples/conflict_kinds.py --width 4096 --padded
Partial recording: the first 64 thread blocks of each launch (2 launches have up to 16,384). ...
Shared memory: 160,895 passes before and 33,919 after. Bank conflicts add 144,175 before and 17,199 after.
Kernel time: 1.35 ms before and 1.13 ms after, a speedup of 1.20x.

Extra passes by kernel
 launches   passes before    passes after   extra before    extra after  kernel
        2         135,168           8,192        126,976              0  transpose
        3          23,199          23,199         15,519         15,519  histogram
        2           2,400           2,400          1,680          1,680  tree_sum
        1             128             128              0              0  scale
        8         160,895          33,919        144,175         17,199  all kernels

Kernel time by kernel
time before  range over rounds   time after  range over rounds        speedup  kernel
    1.33 ms       1.32-1.33 ms      1.10 ms       1.10-1.11 ms          1.20x  transpose
    20.4 us       18.5-22.0 us      19.6 us       18.8-20.6 us  within spread  histogram
    2.34 us       2.24-2.50 us      2.34 us       2.30-2.50 us  within spread  tree_sum
     768 ns         736-832 ns       768 ns         767-800 ns  within spread  scale
    1.35 ms       1.34-1.36 ms      1.13 ms       1.12-1.13 ms          1.20x  all kernels

within spread: the rounds of the two sides lie apart by less than the larger of their spreads, the slowest round of a side minus its fastest, and a rank test of the rounds, the Mann-Whitney U test, finds no difference at the 5% level. The difference can then come from the noise of the rounds, and it counts as neither a speedup nor a slowdown. More rounds let the test find a smaller difference. lanescope time --rounds 15 before after times the two sides again.
```

The padding removes every extra pass of the transpose and makes it 1.20 times faster on an RTX 5070 Laptop GPU. It leaves the three other kernels unchanged, with equal passes in the two recordings. Their speedup column reads `within spread`, a difference smaller than the variation between the rounds, which counts as no change.

> [!TIP]
> Time the two recordings in one `lanescope time` call, which runs them in turns. Kernel times depend on the clock frequency of the GPU. A laptop lowers that frequency to save power. In such a state of the same laptop, the transpose took 2.75 ms before the padding and 1.85 ms after, 1.49 times faster. Times from two separate calls therefore do not compare.

### 🧮 Tune a TPU Kernel

A TPU has no warps. Instead, its compiler schedules every instruction ahead of time. The cost of a TPU kernel comes from the number of bundles, the groups of instructions that the TPU issues in one cycle, from the vector registers that spill to memory, and from the size of the blocks in the on-chip vector memory (VMEM). `lanescope tpu` compiles the Pallas kernels of a JAX function for a chosen TPU through libtpu, the TPU compiler of JAX, and reads the files that the compiler writes. The compile needs no TPU and takes one to three seconds per setting. `--chip` takes v4, v5e, v5p, v6e, or tpu7x, with v5e as the default.

The file of a kernel defines the function `kernel` and the list `inputs` with the shape and data type of each argument. Each keyword argument with a default, such as the block sizes `bm`, `bk`, and `bn` of `examples/tpu_matmul.py`, is a setting that `--set` fixes and `--try` varies. The command `lanescope tpu check` shows the current setting, the defaults of the function with the `--set` values.

```console
$ lanescope tpu check examples/tpu_matmul.py --chip v5e
examples/tpu_matmul.py:kernel for TPU v5e, compiled without a TPU in 1.3 s

kernel.1
  cycles     320,297 in 801 bundles, as the compiler estimates
  registers  70 vector registers at the peak, 19 spill stores, 19 fills
  units      MATMUL 49.7%, VSTORE 22.3%, VPOP 20.0%, VLOAD 17.5%, VALU 15.0% of their slots
  VMEM       1.54 of 16.00 MiB (9.6%)
    input 0            bf16[256,512]    0.50 MiB, 2 blocks
    input 1            bf16[512,256]    0.50 MiB, 2 blocks
    output 0           bf16[256,256]    0.25 MiB, 2 blocks
    scratch            f32[256,256]     0.25 MiB
    internal scratch                    0.04 MiB
  lines      share of the bundles, instructions, and source line
     69.2%  1,168  examples/tpu_matmul.py:14  total_ref[...] += jnp.dot(x_ref[...], y_ref[...…  vld 272, vadd 256, vpop 256
      8.2%    128  examples/tpu_matmul.py:18  out_ref[...] = jnp.tanh(total_ref[...]).astype(…  vpop 64, vpack 32, vst 32
      8.0%     64  examples/tpu_matmul.py:12  total_ref[...] = jnp.zeros_like(total_ref)  vst 64
      0.2%      2  examples/tpu_matmul.py:10  @pl.when(pl.program_id(2) == 0)  sbr 1, scmp 1
      0.2%      2  examples/tpu_matmul.py:16  @pl.when(pl.program_id(2) == pl.num_programs(2)…  sbr 1, scmp 1
    417 instructions come from no source line
  A line counts once in the compiled code, also in a branch that runs on some grid steps only.
```

The input and output blocks take two copies each, since Pallas loads the next block while the kernel computes on the current one. In the example, the line with `jnp.dot` has an instruction in 554 of the 801 bundles (69.2%). The compiler also adds 19 spill stores and 19 fills of vector registers.

The command `lanescope tpu suggest` compiles every combination of the `--try` values, four at a time by default, and ranks the settings by their estimated cycles. The table always keeps the current setting. A setting whose blocks exceed the VMEM limit of the chip appears below the table.

```console
$ lanescope tpu suggest examples/tpu_matmul.py --try bm=256,512,1024 --try bk=512,2048 --try bn=256,512
12 settings of examples/tpu_matmul.py:kernel for TPU v5e, compiled without a TPU in 9 s, 4 at a time

rank    bm    bk   bn   cycles  vs current  spills  VMEM MiB
   1   512  2048  512  141,975       2.26x   2,768     10.04
   2  1024  2048  256  147,446       2.17x   3,304     12.04
   3   512  2048  256  148,528       2.16x   1,386      7.04
   4  1024   512  512  154,231       2.08x     856      7.04
   5   256  2048  512  161,179       1.99x   1,095      7.04
   6   512   512  512  161,261       1.99x     344      4.04
   7   256  2048  256  180,849       1.77x     530      4.54
   8  1024   512  256  186,570       1.72x     422      4.54
   9   512   512  256  229,364       1.40x     166      2.54
  10   256   512  512  230,772       1.39x      88      2.54
  11   256   512  256  320,297     current      38      1.54
1 setting exceeds the VMEM limit of 16.00 MiB: bm=1024 bk=2048 bn=512

Fewest cycles: bm=512 bk=2048 bn=512, 2.26x the current setting by the estimate

The cycles are estimates of the compiler's model, not timed runs. spills counts the stores and loads of the vector registers that the compiler moves to memory, and a setting with many of them may run slower than its estimate. vs current divides the cycles of the current setting by those of the row.
Time the best settings on a TPU with lanescope tpu time.
```

The estimate of the compiler may favor settings that spill, since a spill can cost more on the chip than its model counts. In the example, the three settings with the fewest cycles hold between 1,386 and 3,304 spills, compared with 38 for the current setting. A spill may cost more on the chip than the model counts. Therefore, `lanescope tpu time` runs the settings on a machine with a TPU, with random inputs of the given shapes, and ranks them by their median time.

```bash
lanescope tpu time examples/tpu_matmul.py --try bm=256,512 --try bk=512,2048 --try bn=256,512
```

### 🤖 Use with Coding Agents

```bash
pip install ".[mcp]"
lanescope mcp
```

An MCP client adds the server with the command `lanescope` and the argument `mcp`. With `lanescope mcp --allow-run`, the server also offers the tools `record` and `time`, which run a program on this machine.

## 🏆 Real Projects

Two projects merged a fix for conflicts that LaneScope found in their kernels.

| Project | Kernel | Result | Example |
|---|---|---|---|
| llama.cpp | `lightning_indexer_kernel_mma` | 4.6% to 6.9% faster, merged as [pull request #31803](https://github.com/ggml-org/llama.cpp/pull/31803) | [examples/llama.cpp](examples/llama.cpp) |
| nvForest | `infer_kernel` | 1.02 to 1.15 times faster, merged as [pull request #296](https://github.com/rapidsai/nvforest/pull/296) | [examples/nvforest](examples/nvforest) |

## 🧰 Commands

| Command | Description |
|---|---|
| `record` | Records the memory accesses of a CUDA or Python program |
| `gui` | Opens the browser GUI |
| `summary` | Ranks the kernels and source lines of a recording by their extra passes |
| `time` | Times every kernel of a recorded program without the recorder |
| `compare` | Compares the passes and the kernel times of two recordings |
| `explain` | Lists the memory instructions of a trace, worst first |
| `lanes` | Shows where each thread of a warp lands |
| `suggest` | Ranks the paddings, swizzles, and column layouts of each buffer |
| `whatif` | Counts one layout change of a buffer |
| `report` | Writes an HTML report of a trace |
| `validate` | Compares the counts with Nsight Compute |
| `get-ncu` | Installs Nsight Compute for the local driver |
| `doctor` | Checks whether this machine can record, time, and validate |
| `demo` | Writes the trace of a demo kernel |
| `bench` | Runs the built-in test kernels and their timings |
| `mcp` | Serves the analyses to coding agents |
| `tpu` | Compiles the Pallas kernels of a JAX function for a TPU without a TPU, ranks their block sizes, and times them on a TPU |

Run `lanescope <command> --help` for the options of each command.

## 🎯 Accuracy

On an RTX 4060 Laptop GPU, the counts of LaneScope match those of Nsight Compute in **all 2,710 counts** of its built-in test kernels and in **2,027 of the 2,040 counts** of the PyTorch and Triton examples. On an RTX 5070 Laptop GPU, LaneScope matches **all 764 counts** that `lanescope validate` compares. `lanescope validate` runs the same comparison on any GPU or program.

```bash
lanescope get-ncu                 # installs Nsight Compute for the local driver
lanescope validate --out check
```

## ⚡ Performance

On the RTX 4060, the swizzle that LaneScope ranks first makes its built-in transpose **1.13 to 1.19 times faster** than the plain layout and its matrix multiply **1.72 to 1.77 times faster**. `lanescope bench build` and `lanescope bench time` repeat these timings.

## 📋 Requirements

- Linux or WSL2 with Python 3.11 or later
- For recording and timing, `g++` and an NVIDIA GPU with a driver for CUDA 12.4 or later
- Counts validated on an RTX 4060 and an RTX 5070 Laptop GPU. `lanescope validate` checks them on any other GPU.
- For the TPU mode, the `tpu` extra. Only `lanescope tpu time` needs a TPU.

## 🗂️ Code Layout

These modules carry out the steps of How It Works.

| Step | Module | Description |
|---|---|---|
| 1 | `recorder/` | Records the address of each thread at every memory access, through Compute Sanitizer, and times the kernels of a run without the recorder, through CUPTI |
| 2 | `model/` | Counts wavefronts and sectors from the addresses and marks the conflicts that the input values decide |
| 3 | `summary.py`, `recording_comparison.py` | Add up the counts of every launch by kernel and by source line, and compare two recordings |
| 4 | `fixes/` | Tries paddings, swizzles, and column layouts on the recorded addresses, ranks them, and checks each against the launch limits |
| 5 | `gui/`, `commands/`, `mcp_server.py` | Show the results |
| 6 | `nsight/` | Checks the counts against Nsight Compute |
| TPU | `tpu/` | Compiles Pallas kernels for a TPU without the chip, reads the cycles, spills, VMEM buffers, and source lines from the compiler files, and times the settings on a TPU |

## 🧑‍💻 Development

```bash
pip install -e ".[gpu,mcp]" pytest ruff pyright playwright
python -m playwright install chromium-headless-shell
pytest
```

## 🙏 Acknowledgments

The swizzle notation follows CuTe from NVIDIA CUTLASS. The rules for H100 and newer GPUs come from the NVIDIA developer forum.

## 📄 License

LaneScope is released under the GNU General Public License v3.0 or later. See [LICENSE](LICENSE).
