# Example: the inference kernel of nvForest

LaneScope found a bank conflict in `infer_kernel`, the CUDA kernel behind the GPU inference of nvForest, the RAPIDS library that runs decision tree models. The fix pads the rows of the output workspace of the kernel and makes the kernel **1.15 times faster** for the forest recorded below on an RTX 5070 Laptop GPU.

> [!NOTE]
> nvForest merged the fix on 2026-12-04 as [pull request #296](https://github.com/rapidsai/nvforest/pull/296), commit [`0d4ad9e`](https://github.com/rapidsai/nvforest/commit/0d4ad9e9135ede3aa237b15cf0ec1c1ddb8c2366).

The [live demo](https://aalramadan.github.io/LaneScope/) opens one thread block of the kernel before and after the fix.

Every result below comes from nvForest at commit `301118879851f0a973188ef38551a913f08ffc8d`, the parent of the fix, and at the fix itself, commit `0d4ad9e9135ede3aa237b15cf0ec1c1ddb8c2366`. The two builds use CUDA 13.5. The times come from an RTX 5070 Laptop GPU.

## 🔍 Record the Kernel

The program [`infer_random_forest.cu`](infer_random_forest.cu) grows a random forest and runs the GPU inference of nvForest on random rows. It compiles against the sources of nvForest alone. The commands below build it at the commit before the fix. They then record a breadth-first float32 forest of 100 trees of depth 8, with 100,000 rows, 32 features, and two classes.

```bash
git clone https://github.com/rapidsai/nvforest
cd nvforest
git checkout 301118879851f0a973188ef38551a913f08ffc8d
nvcc -O3 -std=c++20 -arch=sm_120 -lineinfo --expt-relaxed-constexpr --expt-extended-lambda \
    -DNVFOREST_ENABLE_GPU -Icpp/include -Icpp/src -o infer_before \
    path/to/LaneScope/examples/nvforest/infer_random_forest.cu \
    cpp/src/infer0.cu cpp/src/infer2.cu cpp/src/infer4.cu cpp/src/detail/device_buffer.cu
lanescope record --out before --kernel infer_kernel -- \
    ./infer_before breadth f32 100 8 100000 32 2 vector default 32 1
lanescope summary before
```

> [!TIP]
> `-arch=sm_120` names the architecture of an RTX 50 GPU. Another GPU takes its own, such as `sm_89` for an RTX 40 GPU.

```text
before: 2 launches of 1 kernel
Partial recording: the first 64 thread blocks of each launch (2 launches have up to 3,125). ...
Shared memory: 2,406,456 passes where 203,948 would do. Bank conflicts add 2,202,508 of them (91.5%).

Lines by extra passes
  extra passes   ratio  of kernel  launches  line                              kernel
     1,434,508   14.6x      59.6%         2  evaluate_tree.hpp:81 load *       infer_kernel<false, 32u, …>
       384,000   16.0x      16.0%         2  gpu.cuh:163 load                  infer_kernel<false, 32u, …>
       384,000   16.0x      16.0%         2  gpu.cuh:163 store                 infer_kernel<false, 32u, …>
```

## 💥 What Collides

- **Line 163 of `gpu.cuh`**, `output_workspace[output_offset + output_index * num_grove] += ...`, takes 16 times its ideal as a load and again as a store. Each lane of a warp adds to its own row of the workspace. A row starts at `row_index * num_outputs * num_grove`. With 256 threads per block and 32 rows per chunk, `num_grove` is 8. Therefore, the row stride for two classes is 16 floats. The 32 lanes then reach only two banks.
- **Line 81 of `evaluate_tree.hpp`**, `auto input_val = row[cur_node.feature_index()];`, reads one feature of an input row that the block staged in shared memory. The tree picks the feature that a lane reads. LaneScope marks such a line with a star, since its conflicts follow the input values.

## 🛠️ The Fix

`lanescope suggest` ranks the layouts that remove the conflict of line 163, each with its code and its effect on the launch.

```console
$ lanescope suggest before/trace-0.npz --pc 0x17b0
fixes for the shared load at pc 0x17b0 of infer_kernel<false, 32u, …>, line 163
    output_workspace[output_offset + output_index * num_grove] +=
...
1. XOR swizzle Swizzle<4,2,5> on byte offsets
   excessive wavefronts 384000 -> 0, 0 extra bytes
   index i of 4-byte elements: i ^ ((i >> 5) & 0xf)
...
3. pad each 128-byte row by 4 bytes
   excessive wavefronts 384000 -> 0, 64 extra bytes
   index i of 4-byte elements: i + (i / 32) * 1
   __shared__ T tile[16][32 + 1];
   launch: Shared memory per block grows from 6,400 to 6,464 bytes; the SM still holds 4 blocks.
```

The fix that nvForest merged takes the padding. It pads the row stride to the next odd number. An odd stride spreads the rows of the 32 lanes over all 32 banks. The `launch` line of each fix matters for such a change, since a larger workspace can lower the number of thread blocks that a streaming multiprocessor (SM) holds. Therefore, the merged fix pads only where the kernel keeps its launch.

The commands below build the same program at the fix, record it, time the two builds in turns, and compare the two recordings.

```bash
git checkout 0d4ad9e9135ede3aa237b15cf0ec1c1ddb8c2366
nvcc -O3 -std=c++20 -arch=sm_120 -lineinfo --expt-relaxed-constexpr --expt-extended-lambda \
    -DNVFOREST_ENABLE_GPU -Icpp/include -Icpp/src -o infer_after \
    path/to/LaneScope/examples/nvforest/infer_random_forest.cu \
    cpp/src/infer0.cu cpp/src/infer2.cu cpp/src/infer4.cu cpp/src/detail/device_buffer.cu
lanescope record --out after --kernel infer_kernel -- \
    ./infer_after breadth f32 100 8 100000 32 2 vector default 32 1
lanescope time before after
lanescope compare before after
```

## 📊 Results

```text
Shared memory: 2,406,456 passes before and 1,638,584 after. Bank conflicts add 2,202,508 before and 1,434,508 after.
Kernel time: 1.72 ms before and 1.50 ms after, a speedup of 1.15x.
```

The fix removes all 768,000 extra passes of line 163 in the recorded thread blocks. The kernel then takes 1.50 ms in place of 1.72 ms, the medians of five rounds that run the two builds in turns. The two builds print the same digest of their output. Over the eight forest shapes of the pull request, the kernel runs 1.02 to 1.15 times faster.

## 🔭 What Remains

The read of the staged input rows at line 81 of `evaluate_tree.hpp` keeps its 1,434,508 extra passes after the fix. `lanescope suggest before/trace-0.npz` ranks the layouts for this read on the recorded values.

```text
1. store the 32 rows of 128 bytes by columns of 4-byte elements
   excessive wavefronts 717254 -> 63488 on the recorded input, lower in 512 of 512 warps, 0 extra bytes
...
3. pad each 128-byte row by 4 bytes
   excessive wavefronts 717254 -> 65819 on the recorded input, lower in 512 of 512 warps, 128 extra bytes
```

A pad of one float per input row removes 651,435 of the 717,254 extra passes of one launch (90.8%). This gain holds for the recorded input, since the features that the lanes read follow the trees. nvForest at the commit of the fix stages its input rows without such a pad.

nvForest is licensed under the Apache License 2.0.
