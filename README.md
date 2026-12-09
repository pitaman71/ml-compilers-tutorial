# ML compilers tutorial: MLIR by hand

A route through MLIR for an ML compiler engineer who knows the field but not MLIR. It follows four sections: concepts,
dialects, accelerator targeting and workload optimization. **Chapters** explain, and **labs** (marked "a", "b", …)
drive every stage of a flow yourself in the shell: import a PyTorch model, lower it through MLIR's dialects, compile
it for CPU and GPU targets and for a custom RISC-V coprocessor, and run it.

The course treats MLIR as the standard most ML compilers are now built on, and also looks at where it falls short:

- **leveraging parametrics during optimization:** shapes, tile sizes and placements that should stay symbolic
  become constants early
- **leveraging control flow during optimization:** structured transformations stop at branches and loops
- **lowering to asynchronous interaction graphs:** concurrent engines, queues and messages are encoded in sequential
  programs with tokens and waits
- **keeping agents and humans in the loop at every step:** inspecting and explaining decisions, steering them,
  agent-driven search, and review before acceptance

Chapters where these show up end with an **MLIR shortcomings** section: 1.3, 2.2, 2.3, 2.4, 3.2, 3.3, 4.1, 4.2 and
4.3.

The running example of sections III and IV is an asynchronous matrix coprocessor to which long-latency operations
such as matmul are delegated, with transfers between main memory and coprocessor matrix registers and
register-to-register operations.

Two programs go through the labs:

- **`mlp`**: a matmul followed by SiLU, written by hand in MLIR. Small enough to read in full at every stage.
- **`llama`**: the Llama 2 implementation in Karpathy's [llama2.c](https://github.com/karpathy/llama2.c) (`model.py`,
  PyTorch) with the trained `stories15M` weights, checked against PyTorch.

## Contents

**[0. Setup](00-setup.md):** tools on the Mac, the Docker containers, the AWS GPU instance, an optional LLVM source
build.

### I. Conceptual introduction

- [1.1 Compiler frameworks and families](1.1-compiler-frameworks.md): infrastructure, end-to-end compilers,
  frontends, kernel languages; building on upstream MLIR vs. IREE vs. another MLIR-based compiler
- [1.2 Model frameworks and families](1.2-model-frameworks.md): PyTorch, JAX, TensorFlow, ONNX and their paths into
  MLIR; what transformers, MoE, CNNs and other families demand of a compiler
- [1.3 Compiler pass categories](1.3-pass-categories.md): canonicalization, cleanup, raising, transformation,
  bufferization, conversion, target attachment, serialization, translation; scheduling and debugging pipelines
- [1.4 Concept map](1.4-concept-map.md): familiar ML compiler concepts in MLIR terms; the whole flow stage by stage

### II. Dialects

- [2.1 Import dialects](2.1-import-dialects.md): dialects that mimic the input model (`torch`, `stablehlo`, `tosa`, …)
  - [2.1a Lab: Llama 2, PyTorch to MLIR](2.1a-lab-llama-export.md)
- [2.2 Dialect bypasses](2.2-dialect-bypasses.md): what import loses (control flow, loops, dynamic shapes, large
  operations) and how to restore or preserve it
- [2.3 Abstract dialects](2.3-abstract-dialects.md): `linalg`, `tensor`, `arith`, `math`, `scf`, `func`; reading
  MLIR, `linalg.generic`, affine maps, dynamic shapes
- [2.4 Concrete dialects](2.4-concrete-dialects.md): `memref`, `bufferization`, `affine`, `vector`, `gpu`, `async`,
  `transform`
  - [2.4a Lab: The CPU flow, on the MLP](2.4a-lab-cpu-flow-mlp.md)
  - [2.4b Lab: The GPU flow, on the MLP](2.4b-lab-gpu-flow.md)
- [2.5 Device dialects](2.5-device-dialects.md): `llvm`, `nvvm`, `rocdl`, `spirv`, `amx`, `arm_sme`, … and this
  tutorial's `accel`
  - [2.5a Lab: Other CPU targets](2.5a-lab-cpu-targets.md): AArch64 Linux, arm64 macOS, RISC-V
  - [2.5b Lab: GPU via SPIR-V and Metal](2.5b-lab-gpu-metal.md)
  - [2.5c Lab: GPU via PTX and CUDA](2.5c-lab-gpu-cuda.md)
  - [2.5d Lab: Llama 2 through the flows](2.5d-lab-llama-targets.md)

### III. Accelerator targeting

- [3.1 Modeling devices and resources](3.1-modeling-devices.md): CPUs, GPUs, TPUs and coprocessors; where device
  descriptions live
  - [3.1a Lab: An asynchronous matrix coprocessor and its model](3.1a-lab-coprocessor-model.md)
- [3.2 Modeling instructions, operations, events and messages](3.2-modeling-instructions.md)
  - [3.2a Lab: Coprocessor instructions](3.2a-lab-coprocessor-isa.md): encodings from the model into LLVM, inline
    assembly, a C reference model
  - [3.2b Lab: The accel dialect, resources and cost functions](3.2b-lab-coprocessor-dialect.md)
- [3.3 Delegating work to a coprocessor](3.3-delegating.md): what to delegate, where in the flow, how tensors reach
  coprocessor registers
  - [3.3a Lab: The compiler flow with the coprocessor](3.3a-lab-coprocessor-flow.md)

### IV. Workload optimization

- [4.1 Targeting a single coprocessor](4.1-single-coprocessor.md): latency hiding; cost functions that guide
  scheduling
- [4.2 Targeting a single-level coprocessor array](4.2-coprocessor-array.md): sharding large operations into 64×64
  tiles across units
- [4.3 Targeting a multi-level heterogeneous system](4.3-heterogeneous-systems.md): CPU + GPU + coprocessors +
  cards/racks; cost functions that co-optimize communication and computation

**[5. Next steps](5-next-steps.md):** tiling with the Transform dialect, your own dialect, custom instructions,
dynamic shapes, mixture of experts, larger models.

Working files: [accel/](accel/) (the coprocessor's model, generator, dialect definition, schedules, reference model,
tests) and [hetero/](hetero/) (the placement sketch of chapter 4.3).

## Targets in the labs

| Target | Code generated on | Runs on | Lab |
|---|---|---|---|
| x86-64 macOS (this Mac's CPU) | Mac | This Mac | [2.4a](2.4a-lab-cpu-flow-mlp.md) |
| AArch64 Linux | Mac | Docker, `linux/arm64` container (emulated by QEMU) | [2.5a](2.5a-lab-cpu-targets.md) |
| arm64 macOS | Mac | An Apple Silicon Mac (not this Intel Mac) | [2.5a](2.5a-lab-cpu-targets.md) |
| RISC-V 64 Linux | Mac | Docker, `qemu-riscv64` | [2.5a](2.5a-lab-cpu-targets.md) |
| GPU through SPIR-V → Metal (AIR) | Mac | This Mac's AMD Radeon Pro 5500M | [2.5b](2.5b-lab-gpu-metal.md) |
| GPU through PTX → CUDA | Mac | NVIDIA L4 on an AWS g6.xlarge | [2.5c](2.5c-lab-gpu-cuda.md) |
| RISC-V + matrix coprocessor | Mac | This Mac, through the coprocessor's C reference model; a simulator for `.insn` binaries | [3.3a](3.3a-lab-coprocessor-flow.md) |

## Conventions

**Where.** Every lab step says where it runs:

| Name | What it is |
|---|---|
| **Mac** | The Mac shell (Intel, macOS 26, Xcode 15.4). All MLIR and LLVM steps, using Homebrew's `llvm@22` (22.1.8), which includes MLIR |
| **Docker x86** | Ubuntu container `mlir` (`linux/amd64`): PyTorch and torch-mlir, RISC-V linking and QEMU |
| **Docker arm64** | Ubuntu container `mlir-arm64` (`linux/arm64`, emulated): AArch64 linking and running |
| **AWS** | An NVIDIA GPU instance: CUDA linking and running |
| **Apple Silicon Mac** | Any M-series Mac: running arm64 macOS binaries |

Labs 2.x work in `/Users/pitaman/sand/llvm/llama-mlir`; labs 3.x in this repository's `accel/`. The Docker containers
mount `/Users/pitaman/sand/llvm` at the same path, so files pass between the Mac and the containers without copying.

**Inputs and outputs.** Every lab starts with a table of its steps, listing where each runs, its input assets, its
output assets and its status, and every step has its own section. Asset names follow `<program>-<stage>.<ext>`, so
the same commands work for both programs: set `P=mlp` or `P=llama`.

**Status.** In labs, "Verified" means the step was run on this Mac on 2026-12-08 or 2026-12-09 with Homebrew
`llvm@22` 22.1.8 and the result was checked. "Not yet run" means the commands are written from documentation and may
need adjusting. When you run one, fix the file if needed and update its status. Chapters are conceptual: their code is
illustrative unless it says it was run.
