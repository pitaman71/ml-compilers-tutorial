# 5. The GPU flow, on the MLP

The target-independent first half of both GPU flows: buffers → parallel loops → GPU kernels, split into host code and
device code. [06-gpu-metal.md](06-gpu-metal.md) and [07-gpu-cuda.md](07-gpu-cuda.md) continue from this part's
output.

| Step | Where | In | Out | Status |
|---|---|---|---|---|
| 1 | Mac | `mlp-2-bufferized.mlir` (part 3, step 3) | `mlp-g1-parallel.mlir` (`scf.parallel` loops) | Verified |
| 2 | Mac | `mlp-g1-parallel.mlir` | `mlp-g2-gpu.mlir` (host function + `gpu.module` kernels) | Verified |

```sh
cd /Users/pitaman/sand/llvm/llama-mlir
M=/usr/local/opt/llvm@22/bin
P=mlp
```

## Step 1: Lower linalg to parallel loops

**Where:** Mac · **In:** `mlp-2-bufferized.mlir` · **Out:** `mlp-g1-parallel.mlir`

```sh
$M/mlir-opt $P-2-bufferized.mlir --convert-linalg-to-parallel-loops -o $P-g1-parallel.mlir
```

Parallel dimensions become `scf.parallel` loops; reduction dimensions, such as the matmul's k, stay `scf.for`.

## Step 2: Map loops to GPU kernels

**Where:** Mac · **In:** `mlp-g1-parallel.mlir` · **Out:** `mlp-g2-gpu.mlir`

```sh
$M/mlir-opt $P-g1-parallel.mlir --pass-pipeline='builtin.module(
  func.func(gpu-map-parallel-loops, convert-parallel-loops-to-gpu), gpu-kernel-outlining)' \
  -o $P-g2-gpu.mlir
```

- `gpu-map-parallel-loops` marks each parallel loop dimension with a GPU block or thread dimension.
- `convert-parallel-loops-to-gpu` turns the marked loops into `gpu.launch` regions.
- `gpu-kernel-outlining` moves each region into its own `gpu.module` and replaces it with `gpu.launch_func`.

## What you get

`mlp-g2-gpu.mlir` contains:

- **Host code:** `func.func @forward`, which allocates the output buffer and has three `gpu.launch_func` operations,
  each with a grid size, a block size and an argument list.
- **Device code:** three `gpu.module`s (`@forward_kernel`, `@forward_kernel_0`, `@forward_kernel_1`), each holding
  one `gpu.func ... kernel`: the fill, the matmul and the SiLU.

| Kernel module | Does | Arguments, in order |
|---|---|---|
| `@forward_kernel` | fill with 0.0 | `1 : index`, `0 : index`, `0.0 : f32`, output |
| `@forward_kernel_0` | matmul | `1 : index`, `0 : index`, `x`, `w`, output, `8 : index` |
| `@forward_kernel_1` | SiLU | `1 : index`, `0 : index`, output, `1.0 : f32` |

Things to notice:

- **One thread per block.** Each launch uses `blocks in (4, 16, 1) threads in (1, 1, 1)`. `gpu-map-parallel-loops`
  maps every parallel loop dimension to blocks by default. It's correct but very inefficient; tiling the loops and
  mapping tiles to threads fixes it (part 10).
- **The matmul's reduction stays a loop** (`scf.for` over 8) inside each thread.
- **Loop bounds and steps are kernel arguments** (`1`, `0`, `8`). The host has to pass them, so they show up in the
  Metal host program in part 6.
- **No data movement.** The kernels read and write the host's buffers directly. Nothing in this flow copies data to
  GPU memory:
  - **Metal (part 6):** the host program allocates every buffer in memory shared between CPU and GPU.
  - **CUDA (part 7):** the driver uses CUDA managed memory for the inputs, and an edit turns the output allocation
    into `gpu.alloc host_shared`.

  Deciding where data lives and when it moves is a compiler stage of its own, and upstream MLIR doesn't do it for you
  here. Part 14 does it for a coprocessor.
