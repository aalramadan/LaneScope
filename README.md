<div align="center">

# LaneScope

**Find and fix shared-memory bank conflicts in CUDA kernels.**

[![Tests](https://github.com/aalramadan/LaneScope/actions/workflows/tests.yml/badge.svg)](https://github.com/aalramadan/LaneScope/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://github.com/aalramadan/LaneScope/blob/main/pyproject.toml)
[![License GPL v3](https://img.shields.io/badge/license-GPL%20v3-blue)](https://github.com/aalramadan/LaneScope/blob/main/LICENSE)
[![Live demo](https://img.shields.io/badge/demo-live-orange)](https://aalramadan.github.io/LaneScope/)

![LaneScope ranking the conflicts of the demo, explaining the bank conflict of a matrix transpose, showing its fix, and removing the conflicts of a matrix multiply tile with a swizzle](https://raw.githubusercontent.com/aalramadan/LaneScope/main/docs/demo.gif)

</div>

LaneScope records the memory accesses of a running CUDA program, shows which threads collide in shared memory, and ranks the padding or swizzle that removes each conflict. For Tensor Processing Units (TPUs), `lanescope tpu` reports the estimated cycles, spills, and memory use of a Pallas kernel on a machine without a TPU and ranks its block sizes.

## 🌐 Live Demo

Try LaneScope in your browser, with no install.

### 👉 [aalramadan.github.io/LaneScope](https://aalramadan.github.io/LaneScope/)

The demo opens on a summary that ranks the conflicts of the recordings below, largest first. The button "Compare two recordings" then shows llama.cpp before and after its fix, side by side.

| Example | What it shows |
|---|---|
| Transpose | A shared tile read down its columns, a 32-way bank conflict that padding or a swizzle removes |
| Row sums | Threads that each read one 256-byte row of a shared tile, a conflict of the same kind |
| Column sums | Threads that each read one column of a column-major matrix in global memory, one sector per thread |
| Matmul tile | A tile copied with `cp.async` and read with `ldmatrix`, which needs the swizzle of CuTe |
| Histogram | Bins of a shared histogram that the input values pick, a conflict that no padding or swizzle removes |
| llama.cpp indexer | The conflicts LaneScope found in llama.cpp, before and after the fix that llama.cpp merged in [pull request #31803](https://github.com/ggml-org/llama.cpp/pull/31803) ([details](https://github.com/aalramadan/LaneScope/tree/main/examples/llama.cpp)) |
| nvForest inference | The conflict LaneScope found in the inference kernel of nvForest, before and after the fix that nvForest merged in [pull request #296](https://github.com/rapidsai/nvforest/pull/296) ([details](https://github.com/aalramadan/LaneScope/tree/main/examples/nvforest)) |
| TPU results | The estimated cycles, registers, and memory of a matrix multiplication in Pallas on a TPU |

> [!NOTE]
> The page runs the whole analysis inside your browser. Recording your own program needs the local install below.

## ✨ Highlights

| Feature | Description |
|---|---|
| 📊 Run summary | Every kernel and source line of a recording, ranked by the extra passes it causes, with one row per kernel template |
| 🔬 Thread view | Every shared and global memory access, thread by thread, beside its source line, with its cost and its best fix in plain words |
| 📊 Nsight-matching counts | The wavefronts and sectors that Nsight Compute reports, computed from the recorded addresses |
| 🛠️ Fix search | Paddings, swizzles, column layouts, and packings of rows ranked by the conflicts each removes, each written as code, also for conflicts that follow the input values |
| 🚦 Launch check | For each fix, whether the kernel still launches with as many thread blocks per streaming multiprocessor (SM), from its shared memory, threads, registers, and block barriers |
| ⚖️ Before and after | Two recordings side by side in the browser, in the terminal, or as an HTML page, with the passes and the time of each kernel before and after a fix |
| 📄 Nsight Compute reports | The kernels and lines of a report that you already have, ranked by the extra passes that Nsight Compute measured |
| ⏱️ Kernel times | The time of each kernel in a run without the recorder, beside its conflicts |
| 🧮 TPU mode | The estimated cycles, spills, on-chip memory, and busiest source lines of a Pallas kernel for a TPU, compiled without a TPU, with its block sizes ranked |
| 🔌 No rebuild | Any CUDA program, including the Triton kernels that PyTorch compiles |
| 🖥️ Three interfaces | A browser GUI, a command line, and a Model Context Protocol (MCP) server for coding agents |
| 🎮 Tested GPUs | Counts checked against Nsight Compute on an RTX 4060 and an RTX 5070 Laptop GPU |

## ⚙️ How It Works

Shared memory is split into 32 banks. Threads of a warp that need the same bank take turns. Each extra turn costs the kernel one more pass.

1. **Record.** `lanescope record` runs your program under Compute Sanitizer and saves the address that each thread touches in memory.
2. **Count.** LaneScope maps each address to its bank and counts the extra passes of each line of your code.
3. **Fix.** `lanescope suggest` tries paddings, swizzles, column layouts, and packings of rows on the recorded addresses and ranks them by the passes they remove.
4. **Check.** `lanescope time` and `lanescope compare` measure the kernel before and after your fix.

## 📦 Installation

`pipx` installs the command `lanescope` from GitHub into an isolated environment. `uvx` runs the demo once without an install. In a clone of the repository, `pip` installs each part by its name, such as the recorder or the TPU mode.

```bash
pipx install "lanescope[gpu] @ git+https://github.com/aalramadan/LaneScope.git"    # gpu-cuda13 for a driver of CUDA 13.2 or later
uvx --from git+https://github.com/aalramadan/LaneScope.git lanescope gui --demo
```

```bash
git clone https://github.com/aalramadan/LaneScope.git
cd LaneScope
pip install .                # analysis, command line, and GUI
pip install ".[gpu]"         # recording and timing on an NVIDIA GPU
pip install ".[gpu-cuda13]"  # the same with the tools of CUDA 13.2, as for RTX 50 GPUs
pip install ".[tpu]"         # the TPU mode, with JAX and the TPU compiler
```

> [!TIP]
> The analysis and the GUI run without a GPU. Only recording and timing need an NVIDIA GPU and `g++`. The `gpu` extra brings the CUDA tools that the two use, with no CUDA Toolkit to install. The `gpu-cuda13` extra brings the tools of CUDA 13.2 for a driver of CUDA 13.2 or later. Some versions of PyTorch pin another version of these tools, such as PyTorch 2.14 with CUDA 13.0. An environment of its own, as `pipx` makes it, avoids the conflict. On a driver of CUDA 13.0 or 13.1, `lanescope doctor` prints the command that installs the matching tools.

### 🐳 Docker

```bash
docker build -t lanescope .
docker run --rm -p 127.0.0.1:8765:8765 lanescope    # the demo at http://localhost:8765
```

A second image adds recording and timing on an NVIDIA GPU. It needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). The commands see the current folder as `/work`. The build arguments give the image your user and your group. As a result, the recordings that it writes belong to you.

```bash
docker build -t lanescope-gpu --build-arg EXTRAS=gpu-cuda13 \
    --build-arg USER_ID="$(id -u)" --build-arg GROUP_ID="$(id -g)" .    # EXTRAS=gpu for a driver of CUDA 12
docker run --rm --gpus all -v "$PWD:/work" -v lanescope-cache:/cache lanescope-gpu record --out run1 -- ./my_app
docker run --rm -v "$PWD:/work" lanescope summary run1
```

The volume `lanescope-cache` keeps the recorder that the first recording builds and the Nsight Compute that `lanescope get-ncu` installs. The images hold Python and `g++` alone. A program that needs more libraries, such as PyTorch, needs an image that starts with `FROM lanescope-gpu` and installs these libraries.

## 🚀 Quick Start

```bash
lanescope gui --demo                          # opens http://localhost:8765 with the demo kernels
lanescope doctor                              # check that this machine can record
lanescope record --out run1 -- ./my_app       # record a CUDA program
lanescope summary run1                        # rank the lines of every launch by their conflicts
lanescope gui run1                            # explore the recording
lanescope suggest run1                        # rank the fixes of its worst line in the terminal
lanescope time run1                           # time each kernel without the recorder
lanescope compare before after                # compare two recordings, such as before and after a fix
```

## 📖 Usage

### 🔍 Find the Conflicts

`lanescope explain` lists the memory instructions of a trace, worst first. It counts shared-memory wavefronts, the passes that the access of a warp takes, and global-memory sectors, the 32-byte blocks that it moves. The column `of kernel` gives the excess of an instruction as a part of the count of its kernel in the same unit.

```console
$ lanescope demo --out transpose.npz
$ lanescope explain transpose.npz
kernel transpose (synthetic), 512 warp-level accesses

pc       line  space  kind  width  requests  unit        achieved  ideal excessive  of kernel
0x0120     10  shared load      4       128  wavefronts      4096    128      3968      93.9%
0x00a0      5  global load      4       128  sectors          512    512         0       0.0%
0x00b0      5  shared store     4       128  wavefronts       128    128         0       0.0%
0x0130     10  global store     4       128  sectors          512    512         0       0.0%
```

> [!IMPORTANT]
> The shared load at line 10 has a 32-way bank conflict. It takes 4,096 wavefronts, 32 times its ideal of 128.

### 🛠️ Fix Them

`lanescope suggest` ranks the layouts of one buffer by the conflicts that each layout removes. Without `--pc`, it takes the buffer of the worst instruction.

```console
$ lanescope suggest transpose.npz
fixes for the shared load at pc 0x120 of transpose, line 10
    out[(y + j) * n + x] = tile[threadIdx.x][threadIdx.y + j];
buffer 0x0+4096, the accesses of pc 0x120
code for 4-byte elements, T such as float; --element picks another size

1. XOR swizzle Swizzle<5,2,5> on byte offsets
   excessive wavefronts 3968 -> 0, 0 extra bytes
   index i of 4-byte elements: i ^ ((i >> 5) & 0x1f)
   __shared__ T tile[32][32];  // 32 rows cover this 4096-byte buffer; a larger array keeps its rows
   tile[r][c ^ (r & 0x1f)]

2. pad each 128-byte row by 4 bytes
   excessive wavefronts 3968 -> 0, 128 extra bytes
   index i of 4-byte elements: i + (i / 32) * 1
   __shared__ T tile[32][32 + 1];  // 32 rows cover this 4096-byte buffer; a larger array keeps its rows
...
```

Each fix comes with the index and the declaration that produce its layout. The declaration covers the rows of the listed buffer. For a buffer in dynamic shared memory, it becomes a pointer to such rows. On float indices in place of byte offsets, `Swizzle<5,2,5>` is the CuTe `Swizzle<5, 0, 5>`. The code of a kernel may rule out the change that ranks first. Therefore, `lanescope whatif` counts any one change, such as `lanescope whatif run1 --pad 128:4` for the worst line of a recording.

For a recorded kernel, each fix also says what it costs at launch.

```text
   launch: Shared memory per block grows from 6,400 to 6,464 bytes; the SM still holds 4 blocks.
```

A padding makes its buffer larger. A larger buffer can lower the number of thread blocks that an SM holds or exceed the 48 KB of shared memory that a kernel gets without asking. LaneScope checks each fix against these limits with the shared memory, the threads, the registers, and the block barriers of the recorded launch. `lanescope suggest --same-launch` lists only the fixes that keep the launch as it is.

Some layouts break the alignment of a wide access, such as a padding of one float under loads of four floats. The compiler then splits each such access. LaneScope counts the layout with every wide plain load and store of the buffer split into its elements, such as single floats. The fix names these accesses.

```text
   the change breaks the alignment of the wide accesses of pcs 0x1620, 0x1660, ..., and 0x29f0, which the compiler then issues as narrower ones, therefore its counts assume 4-byte accesses
```

Each split adds instructions. Therefore, at equal counts, a layout that keeps every access aligned ranks first. The compiler can also split wide accesses that stay aligned, since the printed code of a swizzle or a column layout indexes single floats. In that case, `suggest` names the accesses and the `--element` size whose code keeps them whole. LaneScope never splits an ldmatrix, a cp.async, or an atomic. It also keeps the width of every access in a kernel whose instruction listing it could not read.

Some conflicts need more than one of these steps. For example, an array may hold one extra column that the kernel never reads. LaneScope then drops the last columns that no recorded access uses and packs the remaining elements by rows or by columns. It also XORs the place of each element in its 128-byte line with bits of the line number. The recorded accesses determine these bits. The index of such a packing takes more arithmetic. Therefore, the list holds one only where it leaves at most half of the extra passes of the best other fix. A trace covers only the recorded blocks. Therefore, check in the source that nothing uses the dropped columns.

```text
1. store the 32 rows of 36 bytes by columns of 4-byte elements without the last column, which no recorded access uses, with the place in each line k of 32 elements XORed with ((k & 0x3) << 1) ^ ((k & 0x4) << 2)
   excessive wavefronts 16 -> 0, 0 extra bytes
```

A loop that clears a buffer with one value works in any order of the elements. Therefore, it can keep its index while the other accesses of the buffer move to a new layout. LaneScope finds such a loop in the trace as the stores of one source line that write the whole buffer in storage order. It then counts the layout with these stores in place and names the line under the fix.

```text
   Line 29 of bitmask.cuh (pcs 0x930 and 0x1110) keeps its index and clears the buffer in storage order, which holds only where it writes the same value everywhere. The trace holds no stored values, therefore check this in the source.
```

At equal counts, a fix that moves every access ranks before such a fix. `lanescope whatif --keep-order 0x930 0x1110` counts any other layout with these stores in place.

A buffer with more than 32,768 distinct accesses, such as the bins of a histogram, would take minutes to count under each of a thousand layouts. Therefore, LaneScope estimates each layout on a sample of 8,192 accesses and counts up to 48 of the best estimates in full. The output names the sample. Every count that it lists is exact. On the histogram kernel of CatBoost, with one million distinct accesses, the search takes 27 seconds in place of eight minutes.

### ⏺️ Record Your Own Program

Recording runs your program under LaneScope and saves the memory address of every thread at each memory access. The GUI and the other commands read these traces.

```bash
lanescope record --out run1 -- ./my_app --size 4096
lanescope record --out triton --kernel matmul_kernel -- python examples/triton_matmul.py
lanescope gui run1
```

> [!TIP]
> `--kernel` records only the kernels whose names contain the given text. A recording keeps the first 64 thread blocks of each launch. `--ctas` picks another range. `--launches` keeps only the first launches of each kernel. The later launches run at about their normal speed, since LaneScope takes its code out of a kernel that it no longer records. In a program that launches CUDA graphs, this code stays in place. For the limit of `--launches`, kernels of one name in two modules are separate kernels, such as the fused kernels that JAX compiles for each program. Compiling with `-lineinfo` adds source lines and is optional. For code inlined from a header, each instruction also names the header line that it comes from. A program that queues many launches without synchronizing gets every launch recorded, since each launch saves its records once its threads finish. A launch keeps up to 262,144 accesses by default, counted once per warp. After a launch exceeds this limit, the next launch of the same kernel with the same grid and block size keeps all its accesses if the machine has enough free memory and disk space. Further launches do the same until these records take 2 GiB. `--capacity` raises the limit for every launch.

A CUDA graph launches many kernels with a single call. LaneScope records every kernel of such a graph as a launch of its own. Therefore, a PyTorch program that uses `torch.compile` with `mode="reduce-overhead"` needs no change. A kernel that a graph repeats within one launch, such as the body of a loop, leaves no trace. In that case, the recording states how many launches it lacks and how to turn the graphs off in PyTorch, JAX, and MLX.

### 📊 Rank Every Launch

A real program launches many kernels. `lanescope summary` adds up the conflicts of every launch by kernel and by source line. The program `examples/conflict_kinds.py` runs a transpose, a histogram, a tree sum, and a scale, each with a different kind of conflict.

```console
$ lanescope record --out run1 -- python examples/conflict_kinds.py
...
$ lanescope summary run1
...
run1: 8 launches of 4 kernels
Shared memory: 58,971 passes where 10,576 would do. Bank conflicts add 48,395 of them (82.1%).

Kernels by extra passes
  extra passes  of kernel  launches  kernel
        31,744      93.9%         2  transpose
        14,971      66.1%         3  histogram
         1,680      70.0%         2  tree_sum
             0       0.0%         1  scale

Lines by extra passes
  extra passes   ratio  of kernel  launches  line                              kernel
        31,744   32.0x      93.9%         2  conflict_kinds.cu:27 load         transpose
        14,971    3.4x      66.1%         3  conflict_kinds.cu:8 atomic *      histogram
         1,120    4.2x      46.7%         2  conflict_kinds.cu:39 load         tree_sum
           560    4.2x      23.3%         2  conflict_kinds.cu:39 store        tree_sum

* The conflicts of this line follow the values that the kernel reads, such as the bins of a histogram. A layout change may remove a part of them, and lanescope suggest ranks each change on the recorded values with the warps whose conflicts it lowers.

Worst line: lanescope suggest run1/trace-3.npz --pc 0x1b0 ranks its fixes, and lanescope gui run1 opens it in the browser.
Kernel times: lanescope time run1 times each kernel with the command of its recording, without the recorder, and lanescope summary then gives the time of each.
```

The column `of kernel` gives the extra passes of a line as a part of all the passes of its kernel. A fix of the line cuts the passes of the kernel by this part. A star marks a line whose banks follow the values that the kernel reads, such as the bins of a histogram. A layout change removes such conflicts in part at most. `lanescope suggest` ranks each change on the recorded values. `lanescope gui run1` opens on the same ranking. A click on a line opens the launch where the line wastes the most passes.

A program built on a template library, such as CUB, launches one kernel per template instance. The summary adds these instances up in one row per template. The generic kernels of CUTLASS, such as the GEMM kernels of cuBLAS, keep one row per instance, since each instance runs the code of another operator. `lanescope summary --instances` lists every instance, while a row of the GUI opens into its instances. In a program with many kernels, `lanescope summary run1 --kernel transpose` adds up only the kernels whose names contain the given text.

### 📄 Start from an Nsight Compute Report

A report of Nsight Compute already holds the passes of each source line. Therefore, `lanescope summary` also reads such a report and ranks its kernels and lines in the same way. The report needs the source counters, which the section `SourceCounters` collects.

```console
$ ncu --section SourceCounters -o report python examples/conflict_kinds.py
...
$ lanescope summary report.ncu-repz
report.ncu-repz: 8 launches of 4 kernels, measured by Nsight Compute
Shared memory: 58,971 passes where 10,576 would do. Bank conflicts add 48,395 of them (82.1%).
...
A report of Nsight Compute holds no addresses. A recording shows the lanes of each access and ranks the fixes, and these commands record the worst kernels:
lanescope record --out FOLDER --kernel transpose -- ./my_app
lanescope record --out FOLDER --kernel histogram -- ./my_app
lanescope record --out FOLDER --kernel tree_sum -- ./my_app
```

The counts equal those of the recording above. However, a report holds no addresses, which LaneScope needs to rank the fixes. Therefore, the output ends with the commands that record the worst kernels. Reading a report takes neither a GPU nor Nsight Compute itself, only the Python package `ncu-report`, which the `gpu` extra installs.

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
Shared memory: 160,304 passes before and 33,328 after. Bank conflicts add 143,584 before and 16,608 after.
Kernel time: 1.25 ms before and 990 us after, a speedup of 1.27x.

Extra passes by kernel
 launches   passes before    passes after   extra before    extra after  kernel
        2         135,168           8,192        126,976              0  transpose
        3          22,608          22,608         14,928         14,928  histogram
        2           2,400           2,400          1,680          1,680  tree_sum
        1             128             128              0              0  scale
        8         160,304          33,328        143,584         16,608  all kernels

Kernel time by kernel
time before  range over rounds   time after  range over rounds         speedup  kernel
    1.23 ms       1.22-1.23 ms       966 us       955-1,006 us           1.27x  transpose
    20.5 us       20.1-24.5 us      20.6 us       20.2-24.4 us   within spread  histogram
    2.40 us       2.27-2.53 us      2.34 us       2.24-2.43 us   within spread  tree_sum
     800 ns         800-801 ns       800 ns         800-800 ns   within spread  scale
    1.25 ms       1.25-1.25 ms       990 us       983-1,029 us           1.27x  all kernels

within spread: the rounds of the two sides lie apart by less than the larger of their spreads, the slowest round of a side minus its fastest, and a rank test of the rounds, the Mann-Whitney U test, finds no difference at the 5% level. The difference can then come from the noise of the rounds, and it counts as neither a speedup nor a slowdown. More rounds let the test find a smaller difference. lanescope time --rounds 15 before after times the two sides again.
```

The padding removes every extra pass of the transpose and makes it 1.27 times faster on an RTX 5070 Laptop GPU. It leaves the three other kernels unchanged, with equal passes in the two recordings. Their speedup column reads `within spread`, a difference smaller than the variation between the rounds, which counts as no change.

`lanescope compare before after -o comparison.html` writes the comparison as an HTML page that opens without LaneScope, for example as the attachment of a pull request. A name that ends in `.md` gives GitHub Markdown instead. The page also lists the source lines whose passes changed most. `lanescope gui before after` shows the same comparison in the browser, where a click on a count opens the launch with the most extra passes.

> [!TIP]
> Time the two recordings in one `lanescope time` call, which runs them in turns. Kernel times depend on the clock frequency of the GPU. A laptop lowers that frequency to save power. In such a state of the same laptop, the transpose took 2.75 ms before the padding and 1.85 ms after, 1.49 times faster. Therefore, times from two separate calls do not compare.

### 🧮 Tune a TPU Kernel

A TPU has no warps. Instead, its compiler schedules every instruction ahead of time. The cost of a TPU kernel comes from the number of bundles, the groups of instructions that the TPU issues in one cycle, from the vector registers that spill to memory, and from the size of the blocks in the on-chip vector memory (VMEM). `lanescope tpu` compiles the Pallas kernels of a JAX function for a chosen TPU through libtpu, the TPU compiler of JAX, and reads the files that the compiler writes. The compile needs no TPU and takes one to three seconds per setting. `--chip` takes v5e, v5p, v6e, or tpu7x, with v5e as the default.

The file of a kernel defines the function `kernel` and the list `inputs` with the shape and data type of each argument. Each keyword argument with a default, such as the block sizes `bm`, `bk`, and `bn` of `examples/tpu_matmul.py`, is a setting that `--set` fixes and `--try` varies. The command `lanescope tpu check` shows the current setting, the defaults of the function with the `--set` values.

```console
$ lanescope tpu check examples/tpu_matmul.py --chip v5e
examples/tpu_matmul.py:kernel for TPU v5e, compiled without a TPU in 2.3 s

kernel.1
  cycles     320,042 in 799 bundles, as the compiler estimates
  registers  70 vector registers at the peak, 19 spill stores, 19 fills
  units      MATMUL 49.8%, VSTORE 22.4%, VPOP 20.0%, VLOAD 17.6%, VALU 15.1% of their slots
  VMEM       1.54 of 16.00 MiB (9.6%)
    input 0            bf16[256,512]    0.50 MiB, 2 blocks
    input 1            bf16[512,256]    0.50 MiB, 2 blocks
    output 0           bf16[256,256]    0.25 MiB, 2 blocks
    scratch            f32[256,256]     0.25 MiB
    internal scratch                    0.04 MiB
  lines      share of the bundles, instructions, and source line
     65.6%  1,104  examples/tpu_matmul.py:14  total_ref[...] += jnp.dot(x_ref[...], y_ref[...…  vadd 256, vpop 256, vld 208
      9.1%    192  examples/tpu_matmul.py:18  out_ref[...] = jnp.tanh(total_ref[...]).astype(…  vld 64, vpop 64, vpack 32
      8.0%     64  examples/tpu_matmul.py:12  total_ref[...] = jnp.zeros_like(total_ref)  vst 64
      0.3%      2  examples/tpu_matmul.py:10  @pl.when(pl.program_id(2) == 0)  sbr 1, scmp 1
      0.3%      2  examples/tpu_matmul.py:16  @pl.when(pl.program_id(2) == pl.num_programs(2)…  sbr 1, scmp 1
    416 instructions come from no source line
  A line counts once in the compiled code, also in a branch that runs on some grid steps only.
```

The input and output blocks take two copies each, since Pallas loads the next block while the kernel computes on the current one. In the example, the line with `jnp.dot` has an instruction in 524 of the 799 bundles (65.6%). The compiler also adds 19 spill stores and 19 fills of vector registers.

The command `lanescope tpu suggest` compiles every combination of the `--try` values and ranks the settings by their estimated cycles. It runs as many compiles at a time as the processors and the free memory allow, at about 6 GiB each, or as many as `--jobs` gives. A compile that takes longer than `--timeout`, 600 seconds by default, stops without ending the search. The table always keeps the current setting. A setting whose blocks exceed the VMEM limit of the chip appears below the table. A warning marks each setting whose grid leaves part of an array out, since its result may be wrong. A setting with a block larger than its array ranks last, since its kernel never runs.

```console
$ lanescope tpu suggest examples/tpu_matmul.py --try bm=256,512,1024 --try bk=512,2048 --try bn=256,512
12 settings of examples/tpu_matmul.py:kernel for TPU v5e, compiled without a TPU in 34 s, 1 at a time

rank    bm    bk   bn   cycles  vs current  spills  VMEM MiB  of limit
   1   512  2048  512  141,959       2.25x   2,768     10.04     62.7%
   2  1024  2048  256  147,432       2.17x   3,304     12.04     75.2%
   3   512  2048  256  148,502       2.16x   1,386      7.04     44.0%
   4  1024   512  512  154,199       2.08x     856      7.04     44.0%
   5   256  2048  512  161,177       1.99x   1,095      7.04     44.0%
   6   512   512  512  161,199       1.99x     344      4.04     25.2%
   7   256  2048  256  180,847       1.77x     530      4.54     28.3%
   8  1024   512  256  186,475       1.72x     422      4.54     28.3%
   9   512   512  256  229,173       1.40x     166      2.54     15.8%
  10   256   512  512  230,646       1.39x      88      2.54     15.8%
  11   256   512  256  320,042     current      38      1.54      9.6%
1 setting exceeds the VMEM limit of 16.00 MiB: bm=1024 bk=2048 bn=512 (18.83 MiB)
A vmem_limit_bytes up to the 128.00 MiB of a TPU v5e may fit the settings that exceed a smaller limit.

Fewest cycles: bm=512 bk=2048 bn=512, 2.25x the current setting by the estimate

The cycles are estimates of the compiler's model, not timed runs. spills counts the stores and loads of the vector registers that the compiler moves to memory, and a setting with many of them may run slower than its estimate. vs current divides the cycles of the current setting by those of the row. VMEM MiB is the VMEM of the kernel that needs the most, and of limit its share of the VMEM limit.
Time the best settings on a TPU with lanescope tpu time.
```

The estimate of the compiler may favor settings that spill, since a spill can cost more on the chip than its model counts. In the example, the three settings with the fewest cycles hold between 1,386 and 3,304 spills, compared with 38 for the current setting. Therefore, `lanescope tpu time` runs the settings on a machine with a TPU, with random inputs of the given shapes, and ranks them by their median time. It also compares the output of each setting with the output of the current one and marks a setting whose output differs.

```bash
lanescope tpu time examples/tpu_matmul.py --try bm=256,512 --try bk=512,2048 --try bn=256,512
```

The option `--json FILE` of the three commands saves their result. `lanescope gui check.json suggest.json` opens such files in the browser, with the cycles, the memory of each buffer, and the busiest source lines of a check, the ranking of a search, and the measured times beside the estimates.

```bash
lanescope tpu check examples/tpu_matmul.py --json check.json
lanescope tpu suggest examples/tpu_matmul.py --try bm=256,512 --try bk=512,2048 --json suggest.json
lanescope gui check.json suggest.json
```

The estimate also takes each value that a kernel loads from memory as zero. The splash attention of JAX, for example, loads a flag for each block that says whether the mask needs the block. With every flag at zero, the estimate leaves out the work of all blocks. Therefore, `tpu check` and `tpu suggest` name each branch and each loop that a loaded value decides.

### 🤖 Use with Coding Agents

```bash
pip install ".[mcp]"
lanescope mcp
```

An MCP client adds the server with the command `lanescope` and the argument `mcp`. Each tool takes a trace or a recording folder, by an absolute path or by a path relative to a root folder of the client. The server also gives the agent the loop of a fix, from a recording through `summary`, `suggest`, and `whatif` to `time` and `compare`. With `lanescope mcp --allow-run`, it offers the tools `record` and `time`, which run a program on this machine, and the tools `tpu_check` and `tpu_suggest`, which run the Python file of a TPU kernel.

## 🏆 Real Projects

Two projects merged a fix for conflicts that LaneScope found in their kernels.

| Project | Kernel | Result | Example |
|---|---|---|---|
| llama.cpp | `lightning_indexer_kernel_mma` | 4.6% to 6.9% faster, merged as [pull request #31803](https://github.com/ggml-org/llama.cpp/pull/31803) | [examples/llama.cpp](https://github.com/aalramadan/LaneScope/tree/main/examples/llama.cpp) |
| nvForest | `infer_kernel` | 1.02 to 1.15 times faster, merged as [pull request #296](https://github.com/rapidsai/nvforest/pull/296) | [examples/nvforest](https://github.com/aalramadan/LaneScope/tree/main/examples/nvforest) |

## 🧰 Commands

| Command | Description |
|---|---|
| `record` | Records the memory accesses of a CUDA or Python program |
| `import` | Turns the launch files of a recording into traces and removes them with `--prune` |
| `build` | Builds the recorder for a GPU architecture |
| `gui` | Opens the browser GUI on recordings, traces, and the saved results of `tpu` |
| `summary` | Ranks the kernels and source lines of a recording or of an Nsight Compute report by their extra passes |
| `time` | Times every kernel of a recorded program without the recorder |
| `compare` | Compares the passes and the kernel times of two recordings, also as an HTML page |
| `explain` | Lists the memory instructions of a trace, worst first |
| `lanes` | Shows where each thread of a warp lands |
| `suggest` | Ranks the paddings, swizzles, column layouts, and packings of rows of a buffer |
| `whatif` | Counts one layout change of a buffer |
| `report` | Writes an HTML report of a trace |
| `validate` | Compares the counts with Nsight Compute |
| `get-ncu` | Installs Nsight Compute for the local driver |
| `doctor` | Checks whether this machine can record, time, and validate, and prints the command that adds what it lacks |
| `gpu-info` | Prints the GPU, its driver, and the CUDA tools found |
| `demo` | Writes the trace of a demo kernel |
| `bench` | Runs the built-in test kernels and their timings |
| `mcp` | Serves the analyses to coding agents |
| `tpu` | Compiles the Pallas kernels of a JAX function for a TPU without a TPU, ranks their block sizes, and times them on a TPU |

Run `lanescope <command> --help` for the options of each command.

## 🎯 Accuracy

On an RTX 4060 Laptop GPU, the counts of LaneScope match those of Nsight Compute in **all 2,710 counts** of its built-in test kernels and in **2,027 of the 2,040 counts** (99.4%) of the PyTorch and Triton examples. The RTX 5070 Laptop GPU gives a match in **all 988 counts** of the test kernels and in **3,120 of the 3,128 counts** (99.7%) of the examples. The other eight counts belong to asynchronous copies into shared memory that run under a predicate, as in the pipelined loops of Triton.

Randomly generated kernels are a harder test. They mix loads, stores, atomic operations, asynchronous copies, and branches, and their builds range from `-O0` to `-O3` with and without debug code (`-G`). Over 998 such kernels on the RTX 5070 Laptop GPU, **52,085 of the 53,256 counts** (97.8%) match. The other 1,171 counts fall into four cases.

- A debug build keeps some functions out of line. LaneScope records their accesses and shows them without a source line (484 counts).
- After a branch, the hardware can regroup the threads of a warp in another way in each run (425 counts).
- Asynchronous copies into shared memory that run under a predicate or read scattered addresses take a number of passes that LaneScope only approximates (138 counts).
- Some atomic operations of shared memory, such as the 64-bit `atomicMin` and `atomicMax`, run as loops whose number of passes depends on the timing of the warps. For these two, the Compute Sanitizer reports no write (124 counts).

`lanescope validate` repeats this comparison on your GPU, for the test kernels, for the examples of a clone, or for your program. It lists some counts in a separate table and leaves them out of its totals. These counts belong to atomic additions of floats in shared memory, which the compiler implements as loops of compare-and-swap instructions. Where several warps update one word, the passes of such a loop depend on the timing of the warps.

```bash
lanescope get-ncu                                              # installs Nsight Compute for the local driver
lanescope validate --out check                                 # the test kernels
lanescope validate --out check-examples --examples examples    # the examples of a clone
lanescope validate --out check-app -- ./my_app                 # your program
```

## ⚡ Performance

On the RTX 4060, the swizzle that LaneScope ranks first makes its built-in transpose **1.13 to 1.19 times faster** than the plain layout and its matrix multiply **1.72 to 1.77 times faster**. `lanescope bench build` and `lanescope bench time` repeat these timings.

## 📋 Requirements

- Linux or WSL2 with Python 3.11 or later
- For recording and timing, `g++` and an NVIDIA GPU with a driver for CUDA 12.4 or later
- Counts validated on an RTX 4060 and an RTX 5070 Laptop GPU. `lanescope validate` checks them on any other GPU.
- For the TPU mode, the `tpu` extra and Python 3.12 or later. Only `lanescope tpu time` needs a TPU.
- The counts leave out distributed shared memory and the copies of the Tensor Memory Accelerator (TMA), which kernels on an H100 or a newer GPU can use. On such a GPU, `lanescope summary` names this gap.

## 🗂️ Code Layout

These modules carry out the steps of How It Works.

| Step | Module | Description |
|---|---|---|
| 1 | `recorder/` | Records the address of each thread at every memory access, through Compute Sanitizer, and times the kernels of a run without the recorder, through CUPTI |
| 2 | `model/` | Counts wavefronts and sectors from the addresses and marks the conflicts that the input values decide |
| 3 | `summary.py`, `recording_comparison.py`, `line_changes.py` | Add up the counts of every launch by kernel and by source line, and compare two recordings |
| 4 | `fixes/` | Tries paddings, swizzles, column layouts, and packings of rows on the recorded addresses, ranks them, and checks each against the launch limits |
| 5 | `gui/`, `commands/`, `mcp_server.py` | Show the results |
| 6 | `nsight/` | Checks the counts against Nsight Compute and ranks the kernels of its reports |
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

LaneScope is released under the GNU General Public License v3.0 or later. See [LICENSE](https://github.com/aalramadan/LaneScope/blob/main/LICENSE).
