# 6. GPU via SPIR-V and Metal

Runs the MLP's kernels on this Mac's AMD Radeon Pro 5500M through Metal. Upstream MLIR can't generate Metal code, so
the device code goes through SPIR-V:

```
gpu kernels ─► spirv dialect ─► .spv (SPIR-V) ─► .metal (Metal Shading Language) ─► .air (Apple IR) ─► .metallib
                 mlir-opt         mlir-translate      spirv-cross                      xcrun metal       xcrun metallib
```

The host side is a hand-written Objective-C program that loads the metallib and launches the kernels. That's the
runtime: allocating buffers, passing arguments, launching, waiting for completion.

**Asset types:**

| Extension | What it is |
|---|---|
| `.spv` | SPIR-V binary: the Khronos group's portable GPU IR, Vulkan variant (`GLCompute` kernels) |
| `.metal` | Metal Shading Language source, a C++-based language |
| `.air` | Apple Intermediate Representation: Apple's LLVM-based GPU IR, one per compiled `.metal` file |
| `.metallib` | A library of compiled Metal functions, loaded by the host program; the GPU driver compiles AIR to the GPU's machine code at load time |

| Step | Where | In | Out | Status |
|---|---|---|---|---|
| 1 | Mac | `mlp-g2-gpu.mlir` (part 5) | `mlp-s0-abi.mlir` (kernels with a SPIR-V workgroup size) | Verified |
| 2 | Mac | `mlp-s0-abi.mlir` | `mlp-s1-spirv.mlir` (host code + `gpu.module`s + `spirv.module`s) | Verified |
| 3 | Mac | `mlp-s1-spirv.mlir` | `forward_kernel.spirv.mlir`, `forward_kernel_0.spirv.mlir`, `forward_kernel_1.spirv.mlir` | Verified |
| 4 | Mac | the three `*.spirv.mlir` | `forward_kernel.spv`, `forward_kernel_0.spv`, `forward_kernel_1.spv` | Verified |
| 5 | Mac | the three `.spv` | `fill.metal`, `matmul.metal`, `silu.metal` | Not yet run |
| 6 | Mac | the three `.metal` | `fill.air`, `matmul.air`, `silu.air` | Not yet run |
| 7 | Mac | the three `.air` | `mlp.metallib` | Not yet run |
| 8 | Mac | — | `mlp_metal_host.m` | Verified (compiles) |
| 9 | Mac | `mlp_metal_host.m` | `mlp-metal` (host executable) | Verified (finds the 5500M) |
| 10 | Mac | `mlp-metal`, `mlp.metallib` | printed output row | Not yet run |

```sh
cd /Users/pitaman/sand/llvm/llama-mlir
M=/usr/local/opt/llvm@22/bin
P=mlp
```

## Step 1: Give each kernel a SPIR-V workgroup size

**Where:** Mac · **In:** `mlp-g2-gpu.mlir` · **Out:** `mlp-s0-abi.mlir`

```sh
sed 's/kernel attributes {known_block_size = array<i32: 1, 1, 1>}/kernel attributes {known_block_size = array<i32: 1, 1, 1>, spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [1, 1, 1]>}/' \
  $P-g2-gpu.mlir > $P-s0-abi.mlir
```

This is an edit, not a pass. `convert-gpu-to-spirv` requires a `spirv.entry_point_abi` attribute giving each kernel's
workgroup size, and release builds of `mlir-opt` have no pass that adds it (upstream's is a test-only pass). The size
matches each kernel's block size of (1, 1, 1). In a real compiler, choosing workgroup sizes is part of your pipeline.

## Step 2: Convert the kernels to the SPIR-V dialect

**Where:** Mac · **In:** `mlp-s0-abi.mlir` · **Out:** `mlp-s1-spirv.mlir`

```sh
$M/mlir-opt $P-s0-abi.mlir --pass-pipeline='builtin.module(lower-affine,
  spirv-attach-target{ver=v1.0 caps=Shader exts=SPV_KHR_storage_buffer_storage_class},
  gpu.module(convert-math-to-spirv), convert-gpu-to-spirv,
  spirv.module(spirv-lower-abi-attrs, spirv-update-vce))' -o $P-s1-spirv.mlir
```

- **`caps=Shader`** selects the Vulkan variant of SPIR-V, the one SPIRV-Cross accepts.
- **`convert-math-to-spirv` must run first:** `convert-gpu-to-spirv` doesn't convert `math.exp` itself.

In the output, each kernel has a `spirv.module` next to its `gpu.module`:

- **Every kernel argument is a storage buffer**, including the scalars: `spirv.GlobalVariable @forward_kernel_arg_N
  bind(0, N)` is descriptor set 0, binding N. The host passes a buffer for each argument, in that order.
- **`index` became `i32`.** The host passes loop bounds as 32-bit integers.
- **`spirv.ExecutionMode ... "LocalSize", 1, 1, 1`** records the workgroup size from step 1.

## Step 3: Extract each SPIR-V module

**Where:** Mac · **In:** `mlp-s1-spirv.mlir` · **Out:** `forward_kernel.spirv.mlir`, `forward_kernel_0.spirv.mlir`,
`forward_kernel_1.spirv.mlir`

```sh
awk '/^  spirv.module @/ { name=$2; sub("@__spv__","",name); out=name ".spirv.mlir" }
     out { print > out }
     /^  }$/ && out { close(out); out="" }' $P-s1-spirv.mlir
```

The serializer in step 4 only accepts a file whose top-level operation is a `spirv.module`, so the host code and GPU
modules have to be removed.

## Step 4: Serialize to SPIR-V binaries

**Where:** Mac · **In:** the three `*.spirv.mlir` · **Out:** `forward_kernel.spv`, `forward_kernel_0.spv`,
`forward_kernel_1.spv`

```sh
for k in forward_kernel forward_kernel_0 forward_kernel_1; do
  $M/mlir-translate --no-implicit-module --serialize-spirv $k.spirv.mlir -o $k.spv
done
od -A d -t x4 -N 4 forward_kernel.spv     # → 07230203, the SPIR-V magic number
```

- `--no-implicit-module` stops the parser from wrapping the file in a `builtin.module`, which `--serialize-spirv`
  rejects.
- To check a binary: `$M/mlir-translate --no-implicit-module --deserialize-spirv forward_kernel_1.spv`.

## Step 5: Convert SPIR-V to Metal Shading Language

**Where:** Mac · **In:** the three `.spv` · **Out:** `fill.metal`, `matmul.metal`, `silu.metal`

```sh
spirv-cross --msl --msl-decoration-binding --rename-entry-point forward_kernel fill   comp forward_kernel.spv   --output fill.metal
spirv-cross --msl --msl-decoration-binding --rename-entry-point forward_kernel matmul comp forward_kernel_0.spv --output matmul.metal
spirv-cross --msl --msl-decoration-binding --rename-entry-point forward_kernel silu   comp forward_kernel_1.spv --output silu.metal
```

- **Renaming is required:** all three functions are called `forward_kernel` and would clash in one library.
- **`--msl-decoration-binding`** makes Metal buffer index N equal SPIR-V binding N, so the host passes arguments in
  the same order as the `gpu.launch_func` operands.
- Read `matmul.metal`: the kernel takes `device` buffer references `[[buffer(0)]]`…`[[buffer(5)]]` and reads its
  block position from `[[threadgroup_position_in_grid]]`.

## Step 6: Compile Metal source to AIR

**Where:** Mac · **In:** `fill.metal`, `matmul.metal`, `silu.metal` · **Out:** `fill.air`, `matmul.air`, `silu.air`

```sh
for k in fill matmul silu; do xcrun -sdk macosx metal -c $k.metal -o $k.air; done
```

## Step 7: Link AIR into a Metal library

**Where:** Mac · **In:** `fill.air`, `matmul.air`, `silu.air` · **Out:** `mlp.metallib`

```sh
xcrun -sdk macosx metallib fill.air matmul.air silu.air -o $P.metallib
```

## Step 8: Write the host program

**Where:** Mac · **In:** — · **Out:** `mlp_metal_host.m`

```objc
// Runs the three MLP kernels from mlp.metallib on the GPU and prints the first output row.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdint.h>

static id<MTLBuffer> buf(id<MTLDevice> d, const void *p, size_t n) {
  return [d newBufferWithBytes:p length:n options:MTLResourceStorageModeShared];
}

int main(void) {
  @autoreleasepool {
    id<MTLDevice> dev = nil;
    for (id<MTLDevice> d in MTLCopyAllDevices())   // prefer the discrete GPU (the Radeon Pro 5500M)
      if (!d.lowPower) dev = d;
    if (!dev) dev = MTLCreateSystemDefaultDevice();
    printf("GPU: %s\n", dev.name.UTF8String);

    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@"mlp.metallib"] error:&err];
    if (!lib) { printf("%s\n", err.localizedDescription.UTF8String); return 1; }

    float x[4 * 8], w[8 * 16], zero = 0.0f, one = 1.0f;
    for (int i = 0; i < 32; i++)  x[i] = (i % 8) * 0.1f;
    for (int i = 0; i < 128; i++) w[i] = (i % 16) * 0.01f - 0.05f;
    int32_t c0 = 0, c1 = 1, c8 = 8;   // index arguments are 32-bit in SPIR-V

    id<MTLBuffer> X = buf(dev, x, sizeof x), W = buf(dev, w, sizeof w);
    id<MTLBuffer> Y = [dev newBufferWithLength:4 * 16 * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> B0 = buf(dev, &c0, 4), B1 = buf(dev, &c1, 4), B8 = buf(dev, &c8, 4);
    id<MTLBuffer> Bzero = buf(dev, &zero, 4), Bone = buf(dev, &one, 4);

    // Kernel name, then its arguments in binding order, as in the gpu.launch_func ops of mlp-g2-gpu.mlir.
    NSArray *launches = @[
      @[@"fill",   @[B1, B0, Bzero, Y]],
      @[@"matmul", @[B1, B0, X, W, Y, B8]],
      @[@"silu",   @[B1, B0, Y, Bone]],
    ];

    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    for (NSArray *launch in launches) {
      id<MTLFunction> fn = [lib newFunctionWithName:launch[0]];
      id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
      if (!ps) { printf("%s\n", err.localizedDescription.UTF8String); return 1; }
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:ps];
      NSArray *args = launch[1];
      for (NSUInteger i = 0; i < args.count; i++)
        [enc setBuffer:args[i] offset:0 atIndex:i];
      // gpu.launch_func ... blocks in (4, 16, 1) threads in (1, 1, 1)
      [enc dispatchThreadgroups:MTLSizeMake(4, 16, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
      [enc endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];

    float *y = Y.contents;
    for (int j = 0; j < 16; j++) printf("%.4f ", y[j]);
    printf("\n");
  }
}
```

How the host program maps onto the IR:

| In `mlp-g2-gpu.mlir` | In the host program |
|---|---|
| `memref.alloc` of the output | `Y`, a buffer in memory shared by CPU and GPU (`MTLResourceStorageModeShared`) |
| `gpu.launch_func @forward_kernel_0::@forward_kernel` | the `matmul` function from the metallib |
| operands of `args(...)` | `setBuffer:atIndex:` in the same order, scalars wrapped in small buffers |
| `blocks in (4, 16, 1) threads in (1, 1, 1)` | `dispatchThreadgroups:threadsPerThreadgroup:` |
| launches in program order | encoders in one command buffer, which run in order |
| function return | `waitUntilCompleted`, then read `Y.contents` |

## Step 9: Build the host program

**Where:** Mac · **In:** `mlp_metal_host.m` · **Out:** `mlp-metal`

```sh
clang -fobjc-arc -O2 mlp_metal_host.m -framework Metal -framework Foundation -o $P-metal
```

## Step 10: Run on the GPU

**Where:** Mac · **In:** `mlp-metal`, `mlp.metallib` · **Out:** printed output row

```sh
./$P-metal
```

Expected: `GPU: AMD Radeon Pro 5500M`, then the same row as the CPU runs in part 3.

## Things to try

- **Private GPU memory:** allocate buffers with `MTLResourceStorageModePrivate` and copy with a blit encoder: the data
  movement a discrete GPU needs, which part 5 left out.
- **The alternative route:** run the same `.spv` files through Vulkan, with MoltenVK translating to Metal at load
  time (`brew install molten-vk`). Less custom code, but you write a Vulkan host instead of a Metal one.
- **Generated host code:** for the Llama model, writing the host program by hand doesn't scale (part 9).
