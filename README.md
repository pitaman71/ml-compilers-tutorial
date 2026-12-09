# MLIR by hand: from PyTorch to CPUs and GPUs

A hands-on route through MLIR for an ML compiler engineer who knows the field but not MLIR. The goal is the
experience of driving every stage of the flow yourself, in the shell: import a PyTorch model, lower it through MLIR's
dialects, compile it for several CPU and GPU targets, and run it. A fast or production-quality result is not the goal.

Two programs go through the flow:

- **`mlp`**: a matmul followed by SiLU, written by hand in MLIR. Small enough to read in full at every stage. Every
  flow is shown on it first.
- **`llama`**: the Llama 2 implementation in Karpathy's [llama2.c](https://github.com/karpathy/llama2.c) (`model.py`,
  PyTorch) with the trained `stories15M` weights. The real Llama 2 design at a tiny size, checked against PyTorch.

The long-term target is an LLM accelerator built on RISC-V with custom instructions; see
[10-next-steps.md](10-next-steps.md).

## Targets

| Target | Code generated on | Runs on | Part |
|---|---|---|---|
| x86-64 macOS (this Mac's CPU) | Mac | This Mac | [03](03-cpu-flow-mlp.md) |
| AArch64 Linux | Mac | Docker, `linux/arm64` container (emulated by QEMU) | [04](04-cpu-targets.md) |
| arm64 macOS | Mac | An Apple Silicon Mac (not this Intel Mac) | [04](04-cpu-targets.md) |
| RISC-V 64 Linux | Mac | Docker, `qemu-riscv64` | [04](04-cpu-targets.md) |
| GPU through SPIR-V → Metal (AIR) | Mac | This Mac's AMD Radeon Pro 5500M | [06](06-gpu-metal.md) |
| GPU through PTX → CUDA | Mac | NVIDIA L4 on an AWS g6.xlarge | [07](07-gpu-cuda.md) |

## Parts

1. [Concept map](01-concept-map.md): familiar ML compiler concepts in MLIR terms, and the whole flow stage by stage
2. [Setup](02-setup.md): tools on the Mac, the Docker containers, the AWS GPU instance, an optional LLVM source build
3. [The CPU flow, on the MLP](03-cpu-flow-mlp.md): linalg → loops → LLVM IR → run on this Mac
4. [Other CPU targets](04-cpu-targets.md): AArch64 Linux, arm64 macOS, RISC-V
5. [The GPU flow, on the MLP](05-gpu-flow.md): linalg → parallel loops → GPU kernels, shared by both GPU targets
6. [GPU via SPIR-V and Metal](06-gpu-metal.md): SPIR-V → Metal Shading Language → AIR → metallib, run with a
   hand-written Metal host program
7. [GPU via PTX and CUDA](07-gpu-cuda.md): NVVM → PTX, host code calling MLIR's CUDA runtime, run on AWS
8. [Llama 2: PyTorch to MLIR](08-llama-export.md): run the PyTorch reference and export three levels of IR
9. [Llama 2 through the flows](09-llama-targets.md): the CPU targets, and what the GPU targets still need
10. [Next steps](10-next-steps.md): tiling, your own dialect, custom RISC-V instructions, mixture of experts
11. [Coprocessor: design](11-coprocessor-design.md): an asynchronous matrix coprocessor, its machine model, and
    whether to build on upstream MLIR, IREE or another compiler
12. [Coprocessor: instructions](12-coprocessor-isa.md): encodings from the model into LLVM's RISC-V backend, inline
    assembly, and a C reference model
13. [Coprocessor: dialect and costs](13-coprocessor-dialect.md): the `accel` dialect, resources, cost functions,
    pass declarations
14. [Coprocessor: compiler flow](14-coprocessor-flow.md): offload decisions, sharding, padding, tensor-to-register
    mapping, latency hiding, register assignment, lowering

The coprocessor parts' working files (model, generator, dialect definition, schedules, reference model, tests) are in
[accel/](accel/).

## Conventions

**Where.** Every step says where it runs:

| Name | What it is |
|---|---|
| **Mac** | The Mac shell (Intel, macOS 26, Xcode 15.4). All MLIR and LLVM steps, using Homebrew's `llvm@22` (22.1.8), which includes MLIR |
| **Docker x86** | Ubuntu container `mlir` (`linux/amd64`): PyTorch and torch-mlir, RISC-V linking and QEMU |
| **Docker arm64** | Ubuntu container `mlir-arm64` (`linux/arm64`, emulated): AArch64 linking and running |
| **AWS** | An NVIDIA GPU instance: CUDA linking and running |
| **Apple Silicon Mac** | Any M-series Mac: running arm64 macOS binaries |

All local steps work in `/Users/pitaman/sand/llvm/llama-mlir`. The Docker containers mount
`/Users/pitaman/sand/llvm` at the same path, so files pass between the Mac and the containers without copying.

**Inputs and outputs.** Every part starts with a table of the steps, listing for each one where it runs, its input
assets, its output assets and its status. Asset names follow the pattern `<program>-<stage>.<ext>`, so the same
commands work for both programs: set `P=mlp` or `P=llama` and run them.

**Status.** "Verified" means the step was run on this Mac on 2026-12-08 or 2026-12-09 with Homebrew `llvm@22` 22.1.8 and the
result was checked. "Not yet run" means the commands are written from documentation and may need adjusting. When you
run one, fix the file if needed and update its status.
# ml-compilers-tutorial
