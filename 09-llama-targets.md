# 9. Llama 2 through the flows

The commands from parts 3–7 work on the Llama model with `P=llama`; only the driver differs. The CPU targets should
work as they are. The GPU targets need two more pieces of work, described at the end.

| Step | Where | In | Out | Status |
|---|---|---|---|---|
| 1 | Mac | `llama.mlir` (part 8) | `llama-1-fused.mlir` | Not yet run |
| 2 | Mac | `llama-1-fused.mlir` | `llama-2-bufferized.mlir` | Not yet run |
| 3 | Mac | `llama-2-bufferized.mlir` | `llama-3-loops.mlir` | Not yet run |
| 4 | Mac | `llama-3-loops.mlir` | `llama-4-llvm.mlir` | Not yet run |
| 5 | Mac | `llama-4-llvm.mlir` | `llama.ll` | Not yet run |
| 6 | Mac | — | `llama_driver.c` | Not yet run |
| 7 | Mac | `llama.ll` | `llama-x86-mac.o` | Not yet run |
| 8 | Mac | `llama-x86-mac.o`, `llama_driver.c` | `llama-x86-mac` | Not yet run |
| 9 | Mac | `llama-x86-mac`, the 8 token ids | predicted next token | Not yet run |
| 10 | as part 4 | `llama.ll`, `llama_driver.c` | `llama-a64-linux`, `llama-a64-mac`, `llama-rv-linux` and their outputs | Not yet run |

```sh
cd /Users/pitaman/sand/llvm/llama-mlir
M=/usr/local/opt/llvm@22/bin
P=llama
```

## Step 1: Fuse elementwise operations

**Where:** Mac · **In:** `llama.mlir` · **Out:** `llama-1-fused.mlir`

```sh
$M/mlir-opt $P.mlir --linalg-fuse-elementwise-ops -o $P-1-fused.mlir
```

Unlike the MLP, this fuses a lot: torch-mlir emits each PyTorch operation as its own `linalg.generic`, so RMSNorm's
pieces, the rotary embedding's multiplies and adds, and SwiGLU's SiLU and multiply merge. Compare the number of
`linalg.generic`s before and after.

If `mlir-opt` 22 fails to parse `llama.mlir`, operations or attributes changed between LLVM 22 and torch-mlir's LLVM.
Build LLVM + MLIR at the commit torch-mlir pins (its `externals/llvm-project` submodule) and set `M` to that build's
`bin` (see [02-setup.md](02-setup.md)).

## Step 2: Bufferize

**Where:** Mac · **In:** `llama-1-fused.mlir` · **Out:** `llama-2-bufferized.mlir`

```sh
$M/mlir-opt $P-1-fused.mlir \
  --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" \
  -o $P-2-bufferized.mlir
```

The weights become `memref.global` constants, which end up in the object file: all 15M parameters, about 60 MB.

## Step 3: Lower linalg to loops

**Where:** Mac · **In:** `llama-2-bufferized.mlir` · **Out:** `llama-3-loops.mlir`

```sh
$M/mlir-opt $P-2-bufferized.mlir --convert-linalg-to-loops -o $P-3-loops.mlir
```

## Step 4: Lower everything to the llvm dialect

**Where:** Mac · **In:** `llama-3-loops.mlir` · **Out:** `llama-4-llvm.mlir`

```sh
$M/mlir-opt $P-3-loops.mlir --pass-pipeline='builtin.module(func.func(llvm-request-c-wrappers),
  expand-strided-metadata, lower-affine, convert-scf-to-cf, finalize-memref-to-llvm,
  convert-math-to-llvm, convert-arith-to-llvm, convert-index-to-llvm, convert-cf-to-llvm,
  convert-func-to-llvm, reconcile-unrealized-casts)' -o $P-4-llvm.mlir
```

If a `math` operation survives, add `convert-math-to-libm` before `convert-math-to-llvm`.

## Step 5: Translate to LLVM IR

**Where:** Mac · **In:** `llama-4-llvm.mlir` · **Out:** `llama.ll`

```sh
$M/mlir-translate --mlir-to-llvmir $P-4-llvm.mlir -o $P.ll
```

## Step 6: Write the driver

**Where:** Mac · **In:** — · **Out:** `llama_driver.c`

```c
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

typedef struct { int64_t *alloc, *data; int64_t offset, sizes[2], strides[2]; } Tokens;
typedef struct { float   *alloc, *data; int64_t offset, sizes[3], strides[3]; } Logits;
void _mlir_ciface_forward(Logits *out, Tokens *in);

int main(int argc, char **argv) {
  if (argc != 9) { fprintf(stderr, "usage: %s <8 token ids>\n", argv[0]); return 1; }
  int64_t t[8];
  for (int i = 0; i < 8; i++) t[i] = atoll(argv[i + 1]);
  Tokens in = {t, t, 0, {1, 8}, {8, 1}};
  Logits out;
  _mlir_ciface_forward(&out, &in);
  float *l = out.data + out.offset;
  int best = 0;
  for (int v = 1; v < out.sizes[2]; v++)
    if (l[v * out.strides[2]] > l[best * out.strides[2]]) best = v;
  printf("next: %d (logit %f)\n", best, l[best * out.strides[2]]);
}
```

`model.py` returns logits for the last position only, so the output is `1×1×32000`. The driver picks the most likely
next token.

## Step 7: Compile to an x86-64 object

**Where:** Mac · **In:** `llama.ll` · **Out:** `llama-x86-mac.o`

```sh
$M/llc -O2 -filetype=obj $P.ll -o $P-x86-mac.o
```

## Step 8: Link

**Where:** Mac · **In:** `llama-x86-mac.o`, `llama_driver.c` · **Out:** `llama-x86-mac`

```sh
clang -O2 llama_driver.c $P-x86-mac.o -o $P-x86-mac
```

## Step 9: Run

**Where:** Mac · **In:** `llama-x86-mac`, the 8 token ids from part 8 · **Out:** predicted next token

```sh
./$P-x86-mac <the 8 token ids>
```

The `next:` token should match `expected next` from part 8. The logit may differ in the last digits because of
different floating-point operation order. A forward pass is about 240 million floating-point operations as scalar
loops: well under a second here.

## Step 10: Other CPU targets

**Where:** as in part 4 · **In:** `llama.ll`, `llama_driver.c` · **Out:** one executable per target and its output

Run each step of [04-cpu-targets.md](04-cpu-targets.md) with `P=llama`, using `llama_driver.c` in place of
`mlp_driver.c` and passing the 8 token ids when running. Under QEMU, expect seconds rather than milliseconds.

## GPU targets: what's still needed

Parts 5–7 work on the Llama model up to the kernels: `llama-g2-gpu.mlir` will contain hundreds of kernels and
launches. Two problems that the MLP avoided must be solved before it runs:

1. **Data placement.** The MLP had one internal buffer, which part 7's step 1 moved to shared memory with `sed`. The
   Llama model has many `memref.alloc`s, which the same `sed` can handle, plus its **weights as `memref.global`s in
   host memory**, which GPU kernels can't read. You need your own pass that allocates GPU memory for each global used
   by a kernel, copies the weights in once, and replaces the uses. Part 14 builds the same kind of placement for a
   coprocessor.

   On the NVIDIA instance, check `nvidia-smi -q | grep -i addressing`. If it reports HMM (heterogeneous memory
   management, available with NVIDIA's open kernel modules on recent Linux kernels), the GPU can read ordinary host
   memory, and the unmodified program may run, slowly.

2. **Metal host code.** Hand-writing launches as in part 6 doesn't scale to hundreds of kernels. Instead, lower the
   host side with `gpu-to-llvm`, as part 7 does for CUDA, and implement the eight `mgpu*` runtime functions it calls
   (part 7, step 4) in Objective-C++ against Metal. Two extra problems:
   - `gpu-module-to-binary` embeds SPIR-V, not a metallib. Your `mgpuModuleLoad` either converts it at load time
     (SPIRV-Cross has a C API, and Metal can compile MSL source at run time), or looks up a metallib built ahead of
     time with part 6's steps 5–7.
   - Kernel scalar arguments are storage buffers on the SPIR-V side, so your `mgpuLaunchKernel` has to wrap them.

The CUDA route only needs problem 1 solved.
