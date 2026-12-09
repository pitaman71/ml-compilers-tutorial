# 1. Concept map

## The main structural difference

Most ML compilers have a few fixed IRs (graph IR → loop IR → target IR). MLIR has a single IR made of **dialects**,
which are namespaced sets of operations and types. Operations from different dialects can sit side by side in the
same function. Lowering is gradual and partial: a pass converts some operations and leaves the rest, so mixed IR is
normal and valid between passes.

Upstream MLIR is a toolkit, not a complete compiler: it has no end-to-end ML pipeline. The complete pipelines are
downstream projects such as IREE, torch-mlir and Triton. IREE's CPU code generation pipeline, which also targets
RISC-V, is the closest MLIR equivalent of a full TVM or XLA pipeline.

## Familiar concepts and their MLIR equivalents

| Concept | MLIR equivalent |
|---|---|
| Graph IR / operator graph (Relay/Relax, HLO, Glow's high-level IR) | Frontend dialects: StableHLO, TOSA, torch. Then **linalg on tensors**, the shared middle layer |
| Compute definitions (TVM `te.compute`, Halide `Func`) | `linalg.generic`: indexing maps, iterator types (parallel/reduction) and a scalar body. Named operations like `linalg.matmul` are special cases of it |
| Schedules (TVM/Halide schedule primitives) | Either C++ passes, or the **Transform dialect**: schedules written as IR, with operations like `transform.structured.tile_using_forall`, `fuse_into_containing_op`, `pad`, `pack`, `vectorize` |
| Operator fusion | Tile-and-fuse on linalg operations, and elementwise fusion passes. In IREE, forming dispatch regions does the job of XLA's fusion |
| Tensor → buffer, buffer assignment, storage scopes | **Bufferization** (One-Shot Bufferize) turns tensors into **memrefs**, which are buffers with shapes, strides, layouts and a **memory-space attribute**. Use memory spaces for scratchpad or SRAM |
| Loop IR (TVM's TIR, polyhedral loop IR) | `scf` (structured loops and conditionals, `scf.forall` for parallel loops) and `affine` (affine loops and index maps with dependence analysis) |
| SIMD and tensorization (TVM `tensorize`) | The `vector` dialect: n-D virtual vectors and `vector.contract`. Hardware-specific dialects match these and replace them with intrinsics |
| Hardware intrinsic layer | Small dialects that wrap specific hardware: **`arm_sme`** and **`amx`** (CPU matrix extensions), `x86vector`, `nvgpu`. A RISC-V custom-instruction dialect belongs here, and `arm_sme`/`amx` are the closest models |
| Code generation | The `llvm` dialect → LLVM IR → `llc`. Calls to custom LLVM intrinsics become LLVM-dialect operations |
| Host/device split, runtime (TVM runtime, XLA's PJRT) | Upstream: the `gpu` dialect (`gpu.launch_func`, async tokens), plus `async`. A full system: IREE's dialects and runtime layer (Flow → Stream → HAL) |
| Pass infrastructure and rewrites | Pattern rewriting with a greedy driver; the **dialect conversion** framework (legal operations, type converter) for lowering; PDLL for declarative patterns. Passes are attached to operation types and run in parallel per function |
| Operator attributes and polymorphism | **Interfaces** let passes work across dialects: `TilingInterface`, `DestinationStyleOpInterface`, `BufferizableOpInterface`, `InferTypeOpInterface` |
| Dynamic shapes | `?` dimensions plus `tensor.dim`. Upstream MLIR has no symbolic shape reasoning like Relax's |
| Quantization | The `quant` dialect's quantized types |
| Testing | `lit` + `FileCheck`: run one pass in `mlir-opt` on a small IR file and check the output |

## The whole flow, stage by stage

Each stage is its own body of work, and a bug in any of them breaks the result.

| Stage | MLIR / LLVM component | What you'd write for your accelerator |
|---|---|---|
| Frontend import | torch-mlir (via `torch.export`), StableHLO, TOSA | Usually nothing, unless the model uses operations the importer doesn't support |
| Graph-level optimization | Canonicalization, constant folding, CSE; frontend dialects' own passes; your own rewrite patterns | Graph rewrites specific to your accelerator, e.g. recognizing attention or MoE routing as single operations |
| Partitioning (host vs. accelerator) | Upstream: build it from outlining utilities and the `gpu` dialect. Complete version: IREE's Flow dialect and dispatch regions | Rules for what goes to the accelerator and what stays on the host |
| Fusion | Linalg elementwise fusion, tile-and-fuse | Fusion choices that fit your on-chip memory |
| Data layout | `linalg.pack`/`unpack`, memref layouts, the data-layout interface | Your accelerator's preferred tensor layouts and where to convert |
| Tiling | `TilingInterface`, `scf.forall`, Transform-dialect tiling | Tile sizes and loop order for your memory hierarchy |
| Bufferization and memory planning | One-Shot Bufferize, memref memory spaces, buffer deallocation | Placement into your memory spaces (scratchpad vs. DRAM), memory reuse |
| Data movement | `memref.copy`, `memref.dma_start`, `nvgpu` async copies as a model | Your DMA operations, double buffering, overlap with compute |
| Scheduling and synchronization | `async` dialect, `gpu` async tokens; IREE's Stream dialect | Your accelerator's queues, barriers and completion signals |
| Vectorization and tensorization | `vector` dialect, `vector.contract` | Patterns that turn `vector.contract` and friends into your instructions |
| Hardware intrinsic dialect | Models: `arm_sme`, `amx`, `x86vector` | Your custom-instruction dialect |
| Lowering to LLVM | Dialect conversion to the `llvm` dialect; `mlir-translate` | Converting your dialect's operations to LLVM intrinsics |
| Instruction selection | LLVM RISC-V backend: TableGen patterns, SelectionDAG / GlobalISel | Patterns that select your custom instructions from those intrinsics |
| Register model | Register classes and calling conventions in TableGen | Any new register files your accelerator adds, such as matrix or tile registers |
| Instruction scheduling | LLVM scheduling models (`RISCVSched*.td`) | Latencies and pipeline resources of your instructions |
| Register allocation | LLVM's register allocators | Spill and reload support for any new register classes |
| Encoding, assembler and disassembler | LLVM's MC layer, generated from the same TableGen files | Encodings, assembly syntax, disassembly of your instructions |
| Linking and packaging | `lld`/`ld`, object file formats | How weights and code are laid out in the final binary |
| Runtime | IREE's HAL as a full model; a small C runtime for a minimal setup | Loading the binary, allocating buffers, launching work, synchronizing |
| Simulation and execution | Spike or QEMU, or the hardware or its RTL simulator | Implementing your instructions in the simulator |
| Testing and debugging | `lit`/`FileCheck`, `mlir-opt` IR printing between passes, `llc` and the MC layer's own tests | Tests for each stage, plus end-to-end comparison with a reference model |

The accelerator's design changes how much there is to write in some rows. A separate device with its own memory
needs real partitioning, data movement and a runtime. RISC-V cores with matrix instructions put more of the work into
the register model, instruction selection and register allocation. Every row still has to be done either way.

## Reading list

- The Linalg rationale document and the bufferization documentation on [mlir.llvm.org](https://mlir.llvm.org)
- The Transform dialect tutorial: `mlir/docs/Tutorials/transform`
- The `arm_sme` dialect source, as a model for a custom-instruction dialect: `mlir/include/mlir/Dialect/ArmSME`
- The Toy tutorial, for ODS (TableGen operation definitions) and dialect conversion: `mlir/docs/Tutorials/Toy`,
  code in `mlir/examples/toy`
- IREE's CPU code generation pipeline, for a complete end-to-end flow
