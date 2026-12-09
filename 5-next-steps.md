# 5. Next steps

Each step below replaces or extends a part of the flows in the labs of section II. Check results against the MLP's expected row
or PyTorch's `expected next` each time.

## Tiling and vectorization with the Transform dialect

Replace `--convert-linalg-to-loops` (CPU) or `--convert-linalg-to-parallel-loops` (GPU) with a schedule written as a
Transform-dialect script, applied with `--transform-interpreter`:

- **CPU:** tile the matmuls, fuse the elementwise consumers into the tiles, vectorize, lower `vector.contract`.
  Compare the AArch64 and RISC-V code with and without `+sve` / `+v`.
- **GPU:** tile to `scf.forall` loops mapped to blocks and threads (`transform.gpu.map_forall_to_blocks`,
  `transform.gpu.map_nested_forall_to_threads`), replacing lab 2.4b's one-thread-per-block launches.

This is MLIR's counterpart of a TVM or Halide schedule. Reference: `mlir/docs/Tutorials/transform`.

## Data placement and a GPU runtime

The two missing pieces from [2.5d-lab-llama-targets.md](2.5d-lab-llama-targets.md): a pass that moves weights and buffers into
GPU memory, and the `mgpu*` runtime functions implemented on Metal. Both correspond directly to stages your
accelerator compiler needs.

## Your own dialect and passes

Start a separate project from `mlir/examples/standalone`, built against Homebrew's `llvm@22` or your own build (see
[00-setup.md](00-setup.md)).

- **Your own tool or plugins.** The usual approach is your own `accel-opt` and `accel-translate` tools with your
  dialects linked in, as IREE, CIRCT and Triton do. You can also build them as plugins for upstream `mlir-opt`
  (`--load-dialect-plugin`, `--load-pass-plugin`; example in `mlir/examples/standalone/standalone-plugin`). Plugins
  have no stable ABI and must match the exact build that loads them.
- **Your dialect's operations:** the ones your accelerator provides, such as matmul tiles, RMSNorm and softmax.
- **Passes:** linalg or vector operations → your dialect → `llvm` dialect.
- **Tests:** a `lit` + `FileCheck` test for each pass.

The Toy tutorial (`mlir/docs/Tutorials/Toy`) covers the ODS and dialect-conversion mechanics. Its code is in the
llvm-project source tree, not in Homebrew. Build it with `-DMLIR_INCLUDE_EXAMPLES=ON`, or copy the chapters into your
own project and adapt their CMake files.

## Custom RISC-V instructions

Labs 3.1a–3.3a work this through for an asynchronous matrix coprocessor, from the machine model to the lowered code. The
summary:

1. **Inline asm with `.insn`:** your lowering emits the custom instructions as raw encodings. No LLVM changes are
   needed, but the compiler can't schedule or optimize around them.
2. **A vendor extension in LLVM's RISC-V backend:** instruction definitions, encodings, intrinsics and selection
   patterns in TableGen under `llvm/lib/Target/RISCV/`, following the existing vendor extensions there. Needs your
   own LLVM build. Keep it as a small patch on a pinned LLVM commit.
3. **Simulator support:** implement the instructions in Spike (or QEMU) so the binaries run.

LLVM has no plugin interface for adding instructions to an existing target, so step 2 always means patching LLVM.

How the accelerator is organized decides much of the compiler's shape. A separate device with its own memory needs
partitioning, data movement and a runtime: the GPU flows of labs 2.4b, 2.5b and 2.5c are the model. RISC-V cores with matrix
instructions put more work into the register model, instruction selection and register allocation: the `arm_sme` /
`amx` dialects are the model.

## Dynamic sequence length and generation

Export with a dynamic sequence dimension (`torch.export.Dim`) to get `tensor<1x?xi64>`, then extend the driver into a
generation loop. Adding a KV cache makes the model stateful, which raises the question of how state is represented in
MLIR and in your runtime.

## Mixture of experts

Replace one feed-forward layer in `model.py` with a small set of experts and a top-k router. Which experts run
depends on the data, and tokens have to be gathered and scattered among experts. Look at how torch-mlir represents
this, then decide how your accelerator and compiler handle it.

## Other references

- **IREE:** a complete MLIR compiler with a host/device split (Flow → Stream → HAL) and a RISC-V CPU backend.
- **CUDA ports of llama2.c**, listed in its README: a Llama forward pass broken into GPU kernels.
- llama2.c's `run.c` is CPU-only, with one flat memory and no offload: a numerical reference, not a model of how an
  accelerator runs the work.

## Larger models

For learning the flow, the tiny model is enough. For larger mixture-of-experts models, memory has to hold all
experts, so memory size decides what runs:

| Model (total / active parameters) | Approx. 4-bit size | Mac memory | AWS |
|---|---|---|---|
| gpt-oss-20b (21B / 3.6B) | ~13 GB | 24 GB+ | g6.xlarge (L4, 24 GB) |
| Qwen3-30B-A3B (30B / 3B) | ~18 GB | 32 GB | g6.xlarge, short context |
| Mixtral 8x7B (47B / 13B) | ~26 GB | 48 GB | g6e.xlarge (L40S, 48 GB, ~$1.86/hour) |
| gpt-oss-120b (117B / 5B) | ~65 GB | 96–128 GB | g6e.12xlarge (4× L40S) |
| DeepSeek V3/R1 (671B / 37B) | 350+ GB | not possible | g6e.48xlarge (barely) or p5.48xlarge |

Prices as of December 2026, AWS us-east-1 on-demand.
