# 3. The CPU flow, on the MLP

Lowers a hand-written linalg function to LLVM IR and runs it on this Mac's CPU. The other CPU targets
([04-cpu-targets.md](04-cpu-targets.md)) start from this part's output, `mlp.ll`.

| Step | Where | In | Out | Status |
|---|---|---|---|---|
| 1 | Mac | — | `mlp.mlir` (linalg on tensors) | Verified |
| 2 | Mac | `mlp.mlir` | `mlp-1-fused.mlir` | Verified |
| 3 | Mac | `mlp-1-fused.mlir` | `mlp-2-bufferized.mlir` (linalg on memrefs) | Verified |
| 4 | Mac | `mlp-2-bufferized.mlir` | `mlp-3-loops.mlir` (`scf` loops) | Verified |
| 5 | Mac | `mlp-3-loops.mlir` | `mlp-4-llvm.mlir` (`llvm` dialect only) | Verified |
| 6 | Mac | `mlp-4-llvm.mlir` | `mlp.ll` (LLVM IR, no target) | Verified |
| 7 | Mac | — | `mlp_driver.c` | Verified |
| 8 | Mac | `mlp.ll` | `mlp-x86-mac.o` (Mach-O x86-64 object) | Verified |
| 9 | Mac | `mlp-x86-mac.o`, `mlp_driver.c` | `mlp-x86-mac` (executable) | Verified |
| 10 | Mac | `mlp-x86-mac` | printed output row | Verified |

Steps 2–6 are target-independent: the same `mlp.ll` feeds every CPU target.

All commands start with:

```sh
cd /Users/pitaman/sand/llvm/llama-mlir
M=/usr/local/opt/llvm@22/bin
P=mlp
```

## Step 1: Write the input

**Where:** Mac · **In:** — · **Out:** `mlp.mlir`

```mlir
func.func @forward(%x: tensor<4x8xf32>, %w: tensor<8x16xf32>) -> tensor<4x16xf32> {
  %zero = arith.constant 0.0 : f32
  %one  = arith.constant 1.0 : f32
  %e = tensor.empty() : tensor<4x16xf32>
  %z = linalg.fill ins(%zero : f32) outs(%e : tensor<4x16xf32>) -> tensor<4x16xf32>
  %y = linalg.matmul ins(%x, %w : tensor<4x8xf32>, tensor<8x16xf32>)
                     outs(%z : tensor<4x16xf32>) -> tensor<4x16xf32>
  %r = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
                       iterator_types = ["parallel", "parallel"]}
       ins(%y : tensor<4x16xf32>) outs(%e : tensor<4x16xf32>) {
  ^bb0(%a: f32, %out: f32):
    %n = arith.negf %a : f32
    %ex = math.exp %n : f32
    %d = arith.addf %one, %ex : f32
    %s = arith.divf %a, %d : f32          // SiLU: a * sigmoid(a)
    linalg.yield %s : f32
  } -> tensor<4x16xf32>
  return %r : tensor<4x16xf32>
}
```

## Step 2: Fuse elementwise operations

**Where:** Mac · **In:** `mlp.mlir` · **Out:** `mlp-1-fused.mlir`

```sh
$M/mlir-opt $P.mlir --linalg-fuse-elementwise-ops -o $P-1-fused.mlir
```

For the MLP this changes nothing. The pass fuses a producer into a consumer only when both are elementwise
`linalg.generic`s. The fill feeds the matmul's accumulator, and the matmul has a reduction loop, so neither pair
qualifies. To see it work, run it on a bias add followed by SiLU: the two `linalg.generic`s become one. On the Llama
model it fuses many operations (part 9).

## Step 3: Bufferize

**Where:** Mac · **In:** `mlp-1-fused.mlir` · **Out:** `mlp-2-bufferized.mlir`

```sh
$M/mlir-opt $P-1-fused.mlir \
  --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" \
  -o $P-2-bufferized.mlir
```

Tensors become memrefs. Bufferization puts the fill, the matmul and the SiLU in one buffer (`memref.alloc`), updated
in place, and the function returns that buffer. Buffers are never freed; add `--buffer-deallocation-pipeline` after
this step to see how MLIR inserts frees.

## Step 4: Lower linalg to loops

**Where:** Mac · **In:** `mlp-2-bufferized.mlir` · **Out:** `mlp-3-loops.mlir`

```sh
$M/mlir-opt $P-2-bufferized.mlir --convert-linalg-to-loops -o $P-3-loops.mlir
```

Every linalg operation becomes a nest of `scf.for` loops with `memref.load` / `memref.store`.

## Step 5: Lower everything to the llvm dialect

**Where:** Mac · **In:** `mlp-3-loops.mlir` · **Out:** `mlp-4-llvm.mlir`

```sh
$M/mlir-opt $P-3-loops.mlir --pass-pipeline='builtin.module(func.func(llvm-request-c-wrappers),
  expand-strided-metadata, lower-affine, convert-scf-to-cf, finalize-memref-to-llvm,
  convert-math-to-llvm, convert-arith-to-llvm, convert-index-to-llvm, convert-cf-to-llvm,
  convert-func-to-llvm, reconcile-unrealized-casts)' -o $P-4-llvm.mlir
```

- `llvm-request-c-wrappers` adds `_mlir_ciface_forward`, a wrapper that takes memref descriptors by pointer. It's
  attached to functions, so it's nested as `func.func(...)`.
- `expand-strided-metadata` and `lower-affine` turn memref indexing into plain arithmetic; they must run before
  `finalize-memref-to-llvm`.
- `--pass-pipeline` can't be combined with individual pass flags such as `--lower-affine`; put every pass inside the
  pipeline string.

## Step 6: Translate to LLVM IR

**Where:** Mac · **In:** `mlp-4-llvm.mlir` · **Out:** `mlp.ll`

```sh
$M/mlir-translate --mlir-to-llvmir $P-4-llvm.mlir -o $P.ll
```

`mlp.ll` has no target triple: MLIR's LLVM lowering doesn't set one, which is why the same file compiles for every CPU
target.

## Step 7: Write the driver

**Where:** Mac · **In:** — · **Out:** `mlp_driver.c`

```c
#include <stdio.h>
#include <stdint.h>

typedef struct { float *alloc, *data; int64_t offset, sizes[2], strides[2]; } M2;
void _mlir_ciface_forward(M2 *out, M2 *x, M2 *w);

int main(void) {
  float x[4 * 8], w[8 * 16];
  for (int i = 0; i < 32; i++)  x[i] = (i % 8) * 0.1f;
  for (int i = 0; i < 128; i++) w[i] = (i % 16) * 0.01f - 0.05f;
  M2 X = {x, x, 0, {4, 8}, {8, 1}}, W = {w, w, 0, {8, 16}, {16, 1}}, Y;
  _mlir_ciface_forward(&Y, &X, &W);
  for (int j = 0; j < 16; j++)
    printf("%.4f ", Y.data[Y.offset + j * Y.strides[1]]);
  printf("\n");
}
```

The struct is MLIR's standard memref descriptor: base pointer, aligned pointer, offset, sizes, strides. With C
wrappers, a returned memref comes back through the first argument.

## Step 8: Compile to an x86-64 object

**Where:** Mac · **In:** `mlp.ll` · **Out:** `mlp-x86-mac.o`

```sh
$M/llc -O2 -filetype=obj $P.ll -o $P-x86-mac.o
```

`llc`'s default target is the host.

## Step 9: Link

**Where:** Mac · **In:** `mlp-x86-mac.o`, `mlp_driver.c` · **Out:** `mlp-x86-mac`

```sh
clang -O2 mlp_driver.c $P-x86-mac.o -o $P-x86-mac
```

## Step 10: Run

**Where:** Mac · **In:** `mlp-x86-mac` · **Out:** printed output row

```sh
./$P-x86-mac
```

Expected output (the first output row):

```
-0.0651 -0.0529 -0.0402 -0.0272 -0.0138 -0.0000 0.0142 0.0288 0.0438 0.0591 0.0749 0.0910 0.1076 0.1245 0.1418 0.1595
```

This matches a plain Python computation of the same matmul and SiLU. Every other target in this tutorial should
print the same row.

## Troubleshooting

- **A `math` operation survives step 5:** add `convert-math-to-libm` before `convert-math-to-llvm`.
- **Another operation survives step 5:** find its dialect and the matching pass with `$M/mlir-opt --help | grep to-llvm`.
- **A pass "can't run on `builtin.module`":** it's attached to functions; nest it as `func.func(...)`.
- **Seeing inside a pipeline:** add `--mlir-print-ir-after-all`, or `--mlir-print-ir-tree-dir=dump/` to write one file
  per pass.
