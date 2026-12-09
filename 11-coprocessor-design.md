# 11. An asynchronous matrix coprocessor: design

Parts 11–14 add a coprocessor to the RISC-V flow and delegate long-latency operations, here matmul, to it:

- **Part 11 (this part):** the example coprocessor, its machine model, and where to build the compiler.
- **Part 12:** instruction encodings, from the model to LLVM's RISC-V backend, inline assembly and a C reference
  model.
- **Part 13:** the `accel` dialect, the cost functions and the passes.
- **Part 14:** the modified compiler flow, step by step, including tensor-to-register mapping, latency hiding and
  sharding across units.

The working files are in [accel/](accel/).

## The example coprocessor

The coprocessor is described entirely by its model, [accel/accel.toml](accel/accel.toml). The values here are an
example; your encodings and latencies replace them.

| Property | Value in the model |
|---|---|
| Host | An RV64GC core. It drives the coprocessor with custom instructions in the RISC-V `custom-0` opcode space (`0x0b`) |
| Units | 4 independent units, each with its own instruction queue (16 entries) |
| Matrix registers | 8 per unit (`m0`–`m7`), each holding a 64×64 tile of `f32` (16 KiB) |
| Engines per unit | A DMA engine (memory ↔ registers, 128 bytes/cycle) and an MMA engine (1024 multiply-adds/cycle). They run in parallel. |
| Dependencies | Each unit tracks read/write dependencies between its own instructions on matrix registers (a scoreboard), so the compiler only has to issue instructions in a correct order |
| Asynchrony | The core issues an instruction into the unit's queue and continues. Memory written by `st` is guaranteed visible, and memory read by `ld` may be reused, only after `wait` for that unit |

**Instructions** (all R-type; the `rd` field holds the unit in bits 4–3 and a matrix register in bits 2–0):

| Instruction | Kind | `funct3` | `rs1` | `rs2` | Latency (cycles) |
|---|---|---|---|---|---|
| `accel.ld u, md, base, stride` | memory → register | 0 | base address (GPR) | row stride in bytes (GPR) | 132 |
| `accel.st u, ms, base, stride` | register → memory | 1 | base address (GPR) | row stride in bytes (GPR) | 132 |
| `accel.zero u, md` | register | 2 | — | — | 4 |
| `accel.mma u, md, ma, mb` | register: `md += ma · mb` (64×64×64) | 3 | `ma` | `mb` | 256 |
| `accel.mov u, md, ms` | register: `md = ms` | 4 | `ms` | — | 16 |
| `accel.wait u` | synchronization | 7 | — | — | — |

The model's other sections (`[host]`) give the main core's matmul throughput and the cost of a `wait`, which the
offload decision needs.

**Consequences for the compiler**, each of which shows up as a pass in part 14:

- **The unit number is encoded in the instruction**, so it must be a compile-time constant. Work for different units
  is unrolled into separate instruction streams.
- **Loads and multiply-adds overlap** only if they use different registers. To hide load latency, the compiler must
  double-buffer tiles across registers. With 8 registers this competes with the number of accumulators: the cost
  model decides the trade-off.
- **One core feeds four units.** If it issues one unit's whole workload first, that unit's 16-entry queue fills and
  the core stalls while the other units sit idle. The compiler must interleave issue across units.
- **There's no runtime and no separate device program.** Unlike the GPU flows, the coprocessor's instructions are in
  the same binary as the CPU code. That makes this closer to Arm SME or Intel AMX than to a GPU, with asynchrony added.

## Where to build it: upstream MLIR, IREE, or another compiler

| | Upstream MLIR + your own tool | IREE | Another MLIR-based compiler |
|---|---|---|---|
| **What you get** | Dialects, transformations (tiling, padding, pipelining, bufferization), the LLVM lowering | A complete compiler and runtime: import from PyTorch/ONNX/JAX, graph partitioning, dispatch formation, data-layout transformations (`linalg.pack` to tile layouts), multi-device scheduling, a RISC-V CPU backend | Depends: see below |
| **What you build** | The driver, the pipeline, the offload decision, everything around your dialect | A codegen path for your coprocessor inside IREE's CPU backend, or a "microkernel" in C/assembly that IREE calls for matmul tiles | Adaptations of someone else's design |
| **Coprocessor fit** | Good: same-binary instructions need no runtime, which upstream lacks anyway | Good: IREE's CPU backend already tiles matmuls to fixed register-tile shapes (for x86 AMX, Arm SME and RISC-V vectors), which is the same problem | Varies |
| **Cost** | More code to write; full control and understanding | A large codebase with its own conventions; it pins LLVM and moves fast, so you track its changes | Often research-grade, less maintained |
| **Best for** | Learning, and a compiler whose shape you control | Running real models end to end soon | Borrowing designs |

Other MLIR-based compilers worth studying for this design:

- **Buddy-MLIR** has a dialect for **Gemmini**, a RISC-V matrix accelerator driven by custom instructions with
  `mvin`/`mvout`/`compute` operations: the closest published precedent to this coprocessor.
- **MLIR-AIE** (AMD's AI Engine compiler) handles arrays of compute tiles with asynchronous DMA and explicit
  double-buffering ("object FIFOs"): a reference for latency hiding and sharding.
- **Triton** has a block-level programming model and an MLIR pipeline, but its backends are built around GPUs.

**Recommendation:** build on upstream MLIR with your own `accel-opt` tool, as parts 12–14 do. It matches your goal of
understanding each stage, and the coprocessor needs no runtime. Once the instruction set is stable and you want whole
models running, port the coprocessor lowering into IREE's CPU backend, or start with an IREE microkernel that uses
the instructions, to get IREE's frontends, partitioning and layout handling. What you build in parts 12–14 carries
over: the dialect, the cost model and the instruction lowering stay the same.

## How the flow changes

Part 3's CPU flow, with the new stages marked:

```
linalg on tensors (part 8 or hand-written)
  ├─ NEW  attach the machine model
  ├─ NEW  offload decision: mark matmuls worth delegating, with a plan (cost functions)
  ├─ NEW  shard and tile marked matmuls: units × 64×64 blocks × K steps; pad partial tiles
  ├─      fuse elementwise operations         (part 3, unchanged)
  ├─      bufferize: tensors → memrefs         (part 3, unchanged)
  ├─ NEW  lower 64×64×64 tile matmuls to accel tile operations (memref views → tile registers)
  ├─ NEW  register blocking and software pipelining (latency hiding)
  ├─ NEW  unroll units and interleave their instruction streams
  ├─ NEW  assign matrix registers
  ├─ NEW  insert waits
  ├─      lower everything else to loops       (part 3, unchanged: the CPU keeps all non-offloaded work)
  ├─ NEW  lower accel operations to inline assembly or reference-model calls
  └─      llvm dialect → LLVM IR → llc for RISC-V   (part 4, unchanged)
```

Operations that aren't marked, such as the MLP's tiny matmul and every elementwise operation, go through the existing
CPU flow untouched.
