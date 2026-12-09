# 7. GPU via PTX and CUDA

Runs the MLP's kernels on an NVIDIA L4 GPU in AWS. Unlike the Metal route, MLIR generates both sides here:

- **Device code:** kernels → `nvvm` dialect → PTX, NVIDIA's portable GPU assembly. The CUDA driver compiles PTX to the
  GPU's machine code (SASS) when the program loads it.
- **Host code:** `gpu.launch_func` → calls into MLIR's CUDA runtime library (`libmlir_cuda_runtime.so`), with the PTX
  embedded in the host object as a constant.

Everything is compiled on the Mac. The AWS instance only links and runs.

**Asset types:**

| Extension | What it is |
|---|---|
| `.ptx` | PTX text: NVIDIA's virtual GPU instruction set, here for `sm_89` (the L4's Ada Lovelace architecture) |
| `-cuda.o` | x86-64 Linux object: the host function, with the PTX for all kernels embedded |
| `libmlir_cuda_runtime.so` | MLIR's thin wrapper over the CUDA driver API (`mgpuModuleLoad`, `mgpuLaunchKernel`, …), built on the instance (part 2) |

| Step | Where | In | Out | Status |
|---|---|---|---|---|
| 1 | Mac | `mlp-g2-gpu.mlir` (part 5) | `mlp-n0-shared.mlir` (output allocated with `gpu.alloc host_shared`) | Verified |
| 2 | Mac | `mlp-n0-shared.mlir` | `mlp-n1-nvvm.mlir` (kernels in the `nvvm` + `llvm` dialects) | Verified |
| 3 | Mac | `mlp-n1-nvvm.mlir` | `mlp-n2-binary.mlir` (kernels replaced by `gpu.binary` holding PTX) | Verified |
| 4 | Mac | `mlp-n2-binary.mlir` | `mlp-n3-llvm.mlir` (host code, `llvm` dialect) | Verified |
| 5 | Mac | `mlp-n3-llvm.mlir` | `mlp-cuda.ll` | Verified |
| 6 | Mac | `mlp-cuda.ll` | `mlp-cuda.o` (ELF x86-64 object, PTX embedded) | Verified |
| 7 | Mac (optional) | `mlp-n1-nvvm.mlir` | `forward_kernel_0.nvvm.mlir` | Verified |
| 8 | Mac (optional) | `forward_kernel_0.nvvm.mlir` | `forward_kernel_0.nvptx.ll` | Verified |
| 9 | Mac (optional) | `forward_kernel_0.nvptx.ll` | `forward_kernel_0.ptx` (standalone PTX, for reading) | Verified |
| 10 | Mac | — | `mlp_driver_cuda.c` | Not yet run |
| 11 | Mac → AWS | `mlp-cuda.o`, `mlp_driver_cuda.c` | the same files on the instance | Not yet run |
| 12 | AWS | `mlp-cuda.o`, `mlp_driver_cuda.c`, `libmlir_cuda_runtime.so` | `mlp-cuda` (executable) | Not yet run |
| 13 | AWS | `mlp-cuda` | printed output row | Not yet run |

```sh
cd /Users/pitaman/sand/llvm/llama-mlir
M=/usr/local/opt/llvm@22/bin
P=mlp
```

## Step 1: Put the output buffer in managed memory

**Where:** Mac · **In:** `mlp-g2-gpu.mlir` · **Out:** `mlp-n0-shared.mlir`

```sh
sed 's/memref.alloc() {alignment = 64 : i64}/gpu.alloc host_shared ()/' $P-g2-gpu.mlir > $P-n0-shared.mlir
```

The kernels write to the output buffer, so it has to live where the GPU can reach it. `gpu.alloc host_shared` becomes
`cuMemAllocManaged`. The inputs `x` and `w` come from the driver, which allocates them the same way (step 10).

## Step 2: Lower the kernels to NVVM

**Where:** Mac · **In:** `mlp-n0-shared.mlir` · **Out:** `mlp-n1-nvvm.mlir`

```sh
$M/mlir-opt $P-n0-shared.mlir --pass-pipeline='builtin.module(lower-affine,
  nvvm-attach-target{chip=sm_89 features=+ptx80 O=3},
  gpu.module(convert-scf-to-cf, convert-gpu-to-nvvm, reconcile-unrealized-casts))' -o $P-n1-nvvm.mlir
```

- `chip=sm_89` is the L4 (and L40S). Others: `sm_86` (A10G), `sm_80` (A100), `sm_90` (H100).
- `convert-scf-to-cf` must run inside the kernel modules first, because `convert-gpu-to-nvvm` doesn't convert the
  matmul kernel's `scf.for`.

## Step 3: Compile the kernels to PTX

**Where:** Mac · **In:** `mlp-n1-nvvm.mlir` · **Out:** `mlp-n2-binary.mlir`

```sh
$M/mlir-opt $P-n1-nvvm.mlir --gpu-module-to-binary='format=isa' -o $P-n2-binary.mlir
```

`format=isa` stops at PTX, which needs no CUDA toolkit on the Mac. `format=bin` or `fatbin` would run NVIDIA's
`ptxas` to produce SASS, which needs the CUDA toolkit installed.

## Step 4: Lower the host code

**Where:** Mac · **In:** `mlp-n2-binary.mlir` · **Out:** `mlp-n3-llvm.mlir`

```sh
$M/mlir-opt $P-n2-binary.mlir --pass-pipeline='builtin.module(func.func(llvm-request-c-wrappers),
  expand-strided-metadata, lower-affine, convert-scf-to-cf, gpu-to-llvm, finalize-memref-to-llvm,
  convert-math-to-llvm, convert-arith-to-llvm, convert-index-to-llvm, convert-cf-to-llvm,
  convert-func-to-llvm, reconcile-unrealized-casts)' -o $P-n3-llvm.mlir
```

`gpu-to-llvm` turns each launch into runtime calls: `mgpuModuleLoadJIT`, `mgpuModuleGetFunction`,
`mgpuStreamCreate`, `mgpuLaunchKernel`, `mgpuStreamSynchronize`, `mgpuStreamDestroy`, `mgpuModuleUnload`,
`mgpuMemAlloc`. This is the whole runtime interface a GPU target needs. A Metal implementation of these functions is
what would let the Metal route use generated host code (part 9).

## Step 5: Translate to LLVM IR

**Where:** Mac · **In:** `mlp-n3-llvm.mlir` · **Out:** `mlp-cuda.ll`

```sh
$M/mlir-translate --mlir-to-llvmir $P-n3-llvm.mlir -o $P-cuda.ll
grep -oE '@mgpu[A-Za-z]+' $P-cuda.ll | sort -u      # the runtime calls from step 4
```

## Step 6: Compile to an x86-64 Linux object

**Where:** Mac · **In:** `mlp-cuda.ll` · **Out:** `mlp-cuda.o`

```sh
$M/llc -O2 -mtriple=x86_64-unknown-linux-gnu -relocation-model=pic -filetype=obj $P-cuda.ll -o $P-cuda.o
```

## Step 7 (optional): Extract one kernel as a plain module

**Where:** Mac · **In:** `mlp-n1-nvvm.mlir` · **Out:** `forward_kernel_0.nvvm.mlir`

```sh
awk '/^  gpu.module @forward_kernel_0 / { out=1; print "module {"; next }
     out && /^  }$/ { print "}"; exit }
     out { print }' $P-n1-nvvm.mlir > forward_kernel_0.nvvm.mlir
```

Steps 7–9 produce a standalone PTX file to read. Step 3 produces the same PTX inside `gpu.binary`.

## Step 8 (optional): Translate the kernel to LLVM IR

**Where:** Mac · **In:** `forward_kernel_0.nvvm.mlir` · **Out:** `forward_kernel_0.nvptx.ll`

```sh
$M/mlir-translate --mlir-to-llvmir forward_kernel_0.nvvm.mlir -o forward_kernel_0.nvptx.ll
```

## Step 9 (optional): Compile the kernel to PTX with llc

**Where:** Mac · **In:** `forward_kernel_0.nvptx.ll` · **Out:** `forward_kernel_0.ptx`

```sh
$M/llc -O3 -mtriple=nvptx64-nvidia-cuda -mcpu=sm_89 -mattr=+ptx80 forward_kernel_0.nvptx.ll -o forward_kernel_0.ptx
```

The file starts with `.version 8.0`, `.target sm_89` and `.visible .entry forward_kernel(`.

## Step 10: Write the CUDA driver

**Where:** Mac · **In:** — · **Out:** `mlp_driver_cuda.c`

It's `mlp_driver.c` with the inputs in CUDA managed memory:

```c
#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>

typedef struct { float *alloc, *data; int64_t offset, sizes[2], strides[2]; } M2;
void _mlir_ciface_forward(M2 *out, M2 *x, M2 *w);

int main(void) {
  float *x, *w;
  cudaMallocManaged((void **)&x, 4 * 8 * sizeof(float), cudaMemAttachGlobal);
  cudaMallocManaged((void **)&w, 8 * 16 * sizeof(float), cudaMemAttachGlobal);
  for (int i = 0; i < 32; i++)  x[i] = (i % 8) * 0.1f;
  for (int i = 0; i < 128; i++) w[i] = (i % 16) * 0.01f - 0.05f;
  M2 X = {x, x, 0, {4, 8}, {8, 1}}, W = {w, w, 0, {8, 16}, {16, 1}}, Y;
  _mlir_ciface_forward(&Y, &X, &W);
  for (int j = 0; j < 16; j++)
    printf("%.4f ", Y.data[Y.offset + j * Y.strides[1]]);
  printf("\n");
}
```

The driver's `cudaMallocManaged` and MLIR's runtime both use the GPU's primary CUDA context, so memory allocated by
one is valid for the other.

## Step 11: Copy the files to the instance

**Where:** Mac → AWS · **In:** `mlp-cuda.o`, `mlp_driver_cuda.c` · **Out:** the same files in the instance's home
directory

```sh
scp $P-cuda.o mlp_driver_cuda.c ubuntu@<instance>:
```

## Step 12: Link

**Where:** AWS · **In:** `mlp-cuda.o`, `mlp_driver_cuda.c`, `libmlir_cuda_runtime.so` · **Out:** `mlp-cuda`

```sh
R=$HOME/llvm-build/lib
gcc -O2 mlp_driver_cuda.c mlp-cuda.o -I/usr/local/cuda/include \
  -L/usr/local/cuda/lib64 -lcudart -L$R -lmlir_cuda_runtime -Wl,-rpath,$R -o mlp-cuda
```

## Step 13: Run on the GPU

**Where:** AWS · **In:** `mlp-cuda` · **Out:** printed output row

```sh
./mlp-cuda
```

Expected: the same row as the CPU runs in part 3.

## Things to try

- `nsys profile ./mlp-cuda` (NVIDIA Nsight Systems, in the Deep Learning AMI) shows each launch and the managed-memory
  page migrations.
- Replace managed memory with `gpu.alloc` (device memory) plus explicit `gpu.memcpy` operations, written into the IR
  by hand: the data movement a real compiler has to generate.
- `--gpu-lower-to-nvvm-pipeline="cubin-chip=sm_89 cubin-format=isa"` runs steps 2–4 as one upstream pipeline. Compare
  its output with yours.
