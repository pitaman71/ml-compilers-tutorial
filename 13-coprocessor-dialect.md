# 13. The accel dialect, resources and cost functions

Builds the MLIR side of the coprocessor: a dialect for tile operations, a loader for the machine model, the cost
functions, and the pass declarations. The pass bodies are in part 14, next to the flow steps they implement.

| Step | Where | In | Out | Status |
|---|---|---|---|---|
| 1 | Mac | `mlir/examples/standalone` (LLVM source) | `accel-opt/` project skeleton | Not yet run |
| 2 | Mac | [AccelOps.td](accel/AccelOps.td) | generated C++ (`AccelOps.h.inc`, `AccelOps.cpp.inc`, `AccelTypes.*.inc`, `AccelDialect.h.inc`) | Verified |
| 3 | Mac | `accel-model.json` (part 12) | `AccelModel.h`, `AccelModel.cpp` (resource and latency loader) | Not yet run |
| 4 | Mac | [accel_cost.py](accel/accel_cost.py), `accel-model.json` | offload and blocking decisions for sample shapes | Verified |
| 5 | Mac | — | `AccelCost.h`, `AccelCost.cpp` (the same cost functions in C++) | Not yet run |
| 6 | Mac | — | `Passes.td` (pass declarations) | Not yet run |
| 7 | Mac | the project | `accel-opt` executable | Not yet run |

## Step 1: Create the project

**Where:** Mac · **In:** `mlir/examples/standalone` from an llvm-project checkout · **Out:** `accel-opt/`

Copy the standalone example and rename `standalone`/`Standalone` to `accel`/`Accel` throughout. Its layout:

```
accel-opt/
  CMakeLists.txt                 find_package(MLIR), add_subdirectory(include lib accel-opt)
  include/Accel/AccelOps.td      step 2
  include/Accel/Passes.td        step 6
  lib/Accel/                     dialect, model, cost functions, passes (part 14)
  accel-opt/accel-opt.cpp        registers upstream dialects and passes, plus yours
  test/                          lit tests, one per pass
```

Build it against Homebrew's MLIR with the CMake command from [02-setup.md](02-setup.md).

## Step 2: Define the dialect

**Where:** Mac · **In:** [accel/AccelOps.td](accel/AccelOps.td) · **Out:** generated C++

The dialect has one type and six operations:

| ODS definition | Syntax | Meaning |
|---|---|---|
| `Accel_TileType` | `!accel.tile<64, 64, f32>` | A value held in one matrix register. Before register assignment these are ordinary SSA values. |
| `Accel_TileLoadOp` | `%t = accel.tile_load unit(0) %view : memref<64x64xf32, strided<[?, 1], offset: ?>> -> !accel.tile<64, 64, f32>` | Memory → register (`ld`). Declared as reading `%view`. |
| `Accel_TileStoreOp` | `accel.tile_store unit(0) %t, %view : !accel.tile<64, 64, f32>, memref<…>` | Register → memory (`st`). Declared as writing `%view`. |
| `Accel_TileZeroOp` | `%t = accel.tile_zero unit(0) : !accel.tile<64, 64, f32>` | `zero` |
| `Accel_TileMmaOp` | `%r = accel.tile_mma unit(0) %acc, %a, %b : !accel.tile<64, 64, f32>` | `mma`: `%r = %acc + %a · %b` |
| `Accel_TileMoveOp` | `%r = accel.tile_move unit(0) %t : !accel.tile<64, 64, f32>` | `mov` |
| `Accel_WaitOp` | `accel.wait unit(0)` | `wait`. Declared as reading and writing all memory, so nothing moves across it. |

Design points:

- **Tiles are SSA values** until register assignment (part 14, step 12). Passes such as pipelining can then use
  MLIR's normal dataflow, and the register assignment sees exactly which tiles are alive at once.
- **Asynchrony is in the memory effects, not the types.** `tile_load` and `tile_store` declare which views they read
  and write, and `wait` is a full barrier. The wait-insertion pass (part 14, step 13) uses those effects to find
  where the CPU first touches memory the coprocessor may still be using.
- **`tile_mma`, `tile_zero` and `tile_move` are `Pure`**: on SSA values they have no side effects, so dead ones are
  removed and duplicates merged like any arithmetic.
- **The unit is an attribute**, because it's encoded in the instruction.

The `tile_mma` definition:

```tablegen
def Accel_TileMmaOp : Accel_Op<"tile_mma", [Pure, AllTypesMatch<["acc", "a", "b", "result"]>]> {
  let summary = "acc + a * b on 64x64 tiles";
  let arguments = (ins I64Attr:$unit, Accel_TileType:$acc, Accel_TileType:$a, Accel_TileType:$b);
  let results = (outs Accel_TileType:$result);
  let assemblyFormat = "`unit` `(` $unit `)` $acc `,` $a `,` $b attr-dict `:` type($result)";
}
```

`AllTypesMatch` is needed because the assembly format writes one type; without it, `mlir-tblgen` reports that the
operand types can't be inferred.

Generate the C++ to check the definitions:

```sh
cd /Users/pitaman/sand/llvm/mlir-tutorial/accel
T=/usr/local/opt/llvm@22/bin/mlir-tblgen
I=-I/usr/local/opt/llvm@22/include
$T -gen-dialect-decls $I AccelOps.td -o AccelDialect.h.inc
$T -gen-typedef-decls $I AccelOps.td -o AccelTypes.h.inc
$T -gen-typedef-defs  $I AccelOps.td -o AccelTypes.cpp.inc
$T -gen-op-decls      $I AccelOps.td -o AccelOps.h.inc
$T -gen-op-defs       $I AccelOps.td -o AccelOps.cpp.inc
```

In the project, CMake runs these through `add_mlir_dialect(AccelOps accel)`.

## Step 3: Load the coprocessor resources from the model

**Where:** Mac · **In:** `accel-model.json` · **Out:** `AccelModel.h`, `AccelModel.cpp`

Every resource in the model has a consumer in the flow:

| Resource in `accel.toml` | Used by |
|---|---|
| `coprocessor.units` | Sharding: how many blocks run at once (part 14, steps 3 and 7) |
| `coprocessor.queue_depth` | Interleaving: how many instructions may be issued to one unit ahead of time (step 11) |
| `registers.count` | Register blocking and pipelining feasibility (steps 9 and 10); register assignment (step 12) |
| `registers.rows`, `registers.cols`, `registers.element` | Tile sizes for tiling and padding (steps 3 and 4) |
| `engines.dma`, `engines.mma` and each instruction's `latency` | Cost functions (step 5 here) |
| `host.macs_per_cycle`, `host.wait_cycles` | The offload decision (step 2 of part 14) |
| each instruction's `funct3`, `rs1`, `rs2` | The `.insn` lowering (step 15) |

The loader (sketch, not compiled):

```cpp
// AccelModel.h
struct AccelModel {
  int64_t units, queueDepth, numRegs, tileRows, tileCols;
  double hostMacsPerCycle, waitCycles;
  llvm::StringMap<int64_t> latency;    // by instruction name: "ld", "mma", ...
  llvm::StringMap<int64_t> funct3;

  static mlir::FailureOr<AccelModel> load(llvm::StringRef path);
};

// AccelModel.cpp
mlir::FailureOr<AccelModel> AccelModel::load(llvm::StringRef path) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer)
    return mlir::failure();
  llvm::Expected<llvm::json::Value> json = llvm::json::parse((*buffer)->getBuffer());
  if (!json) {
    llvm::consumeError(json.takeError());
    return mlir::failure();
  }
  const llvm::json::Object &root = *json->getAsObject();
  const llvm::json::Object &cop = *root.getObject("coprocessor");
  const llvm::json::Object &regs = *root.getObject("registers");
  const llvm::json::Object &host = *root.getObject("host");

  AccelModel m;
  m.units = *cop.getInteger("units");
  m.queueDepth = *cop.getInteger("queue_depth");
  m.numRegs = *regs.getInteger("count");
  m.tileRows = *regs.getInteger("rows");
  m.tileCols = *regs.getInteger("cols");
  m.hostMacsPerCycle = *host.getNumber("macs_per_cycle");
  m.waitCycles = *host.getNumber("wait_cycles");
  for (const llvm::json::Value &v : *root.getArray("instruction")) {
    const llvm::json::Object &insn = *v.getAsObject();
    llvm::StringRef name = *insn.getString("name");
    m.latency[name] = *insn.getInteger("latency");
    m.funct3[name] = *insn.getInteger("funct3");
  }
  return m;
}
```

A real loader checks every lookup instead of dereferencing it, and reports a diagnostic for a malformed model.

## Step 4: Prototype the cost functions

**Where:** Mac · **In:** [accel_cost.py](accel/accel_cost.py), `accel-model.json` · **Out:** decisions for sample shapes

Prototyping in Python first makes the model's consequences easy to explore before writing C++. The cost functions:

- **CPU time** for an M×N×K matmul: `M·N·K / host.macs_per_cycle`.
- **Coprocessor time** for a block of `bm × bn` output tiles, with A and B tiles double-buffered:
  - Every dimension is padded up to a multiple of 64: `tm, tn, tk` tiles.
  - One K step runs `bm·bn` multiply-adds on the MMA engine and loads `bm + bn` tiles on the DMA engine. The engines
    overlap, so the step takes `max(bm·bn·lat(mma), (bm+bn)·lat(ld))`.
  - A block costs a prologue (first loads, not hidden, plus zeroing the accumulators), `tk` K steps, and `bm·bn`
    stores.
  - Blocks are dealt to units in waves: `ceil(blocks / units)` waves, plus one `wait`.
- **Register feasibility:** `bm·bn` accumulators + `2·(bm + bn)` double-buffered A and B tiles ≤ `registers.count`.

```sh
cd /Users/pitaman/sand/llvm/mlir-tutorial/accel
python3 gen_accel.py accel.toml generated
for s in "4 16 8" "8 288 288" "8 768 288" "256 256 512"; do python3 accel_cost.py generated/accel-model.json ${=s} | head -1; done
```

(`${=s}` splits the string into three arguments in zsh.)

```
4x16x8: cpu 64 cycles; accel 704 cycles with 1x1 blocks -> keep on CPU
8x288x288: cpu 82,944 cycles; accel 3,268 cycles with 1x2 blocks -> OFFLOAD
8x768x288: cpu 221,184 cycles; accel 5,200 cycles with 1x1 blocks -> OFFLOAD
256x256x512: cpu 4,194,304 cycles; accel 9,568 cycles with 1x2 blocks -> OFFLOAD
```

What the numbers show:

- **The MLP's 4×16×8 matmul stays on the CPU.** The coprocessor's fixed costs (loads, stores, a wait) exceed the whole
  CPU computation.
- **Llama's 8×288×288 matmuls are offloaded** even though padding 8 rows to 64 wastes seven-eighths of each tile.
- **With 8 registers, the best block is 1×2:** 2 accumulators + 2·(1 + 2) = 8 registers, all used. Each K step
  loads 3 tiles (396 cycles) behind 2 multiply-adds (512 cycles), so the MMA engine never waits. A 2×2 block would
  need 12 registers.

Running one shape prints every feasible block for comparison:

```sh
python3 accel_cost.py generated/accel-model.json 2048 2048 2048
```

## Step 5: Port the cost functions to C++

**Where:** Mac · **In:** — · **Out:** `AccelCost.h`, `AccelCost.cpp`

The same functions, for the passes (sketch, not compiled):

```cpp
struct AccelPlan {
  int64_t bm, bn;           // output tiles per block
  int64_t stages;           // software-pipeline depth (part 14, step 10)
  double cycles;
};

static double cpuCycles(const AccelModel &m, int64_t M, int64_t N, int64_t K) {
  return double(M) * N * K / m.hostMacsPerCycle;
}

static bool fitsRegisters(const AccelModel &m, int64_t bm, int64_t bn) {
  return bm * bn + 2 * (bm + bn) <= m.numRegs;
}

static double accelCycles(const AccelModel &m, int64_t M, int64_t N, int64_t K, int64_t bm, int64_t bn) {
  int64_t tm = llvm::divideCeil(M, m.tileRows), tn = llvm::divideCeil(N, m.tileCols),
          tk = llvm::divideCeil(K, m.tileCols);
  double ld = m.latency.lookup("ld"), mma = m.latency.lookup("mma");
  double kStep = std::max(bm * bn * mma, (bm + bn) * ld);
  double prologue = (bm + bn) * ld + bm * bn * m.latency.lookup("zero");
  double block = prologue + tk * kStep + bm * bn * m.latency.lookup("st");
  int64_t blocks = llvm::divideCeil(tm, bm) * llvm::divideCeil(tn, bn);
  return llvm::divideCeil(blocks, m.units) * block + m.waitCycles;
}

// Pipeline depth: how many K steps ahead loads must be issued so they finish before the
// multiply-adds that use them. One stage ahead suffices when loads take no longer than compute.
static int64_t pipelineStages(const AccelModel &m, int64_t bm, int64_t bn) {
  double loads = (bm + bn) * m.latency.lookup("ld"), compute = bm * bn * m.latency.lookup("mma");
  return 1 + int64_t(std::ceil(loads / compute));
}

std::optional<AccelPlan> bestPlan(const AccelModel &m, int64_t M, int64_t N, int64_t K) {
  std::optional<AccelPlan> best;
  for (int64_t bm = 1; bm < m.numRegs; ++bm)
    for (int64_t bn = 1; bn < m.numRegs; ++bn) {
      if (!fitsRegisters(m, bm, bn))
        continue;
      double c = accelCycles(m, M, N, K, bm, bn);
      if (!best || c < best->cycles)
        best = AccelPlan{bm, bn, pipelineStages(m, bm, bn), c};
    }
  if (!best || best->cycles >= cpuCycles(m, M, N, K))
    return std::nullopt;     // keep on the CPU
  return best;
}
```

`pipelineStages` is a cost function for scheduling: with deeper pipelines, `fitsRegisters` must count
`stages · (bm + bn)` buffered tiles instead of `2 · (bm + bn)`.

## Step 6: Declare the passes

**Where:** Mac · **In:** — · **Out:** `include/Accel/Passes.td`

```tablegen
include "mlir/Pass/PassBase.td"

class AccelModelPass<string name, string anchor> : Pass<name, anchor> {
  let options = [Option<"modelPath", "model", "std::string", "\"accel-model.json\"",
                        "Path of the coprocessor machine model">];
}

def AccelOffload : AccelModelPass<"accel-offload", "mlir::ModuleOp"> {
  let summary = "Mark matmuls that are cheaper on the coprocessor, with a plan";
}
def AccelDistributeUnits : AccelModelPass<"accel-distribute-units", "mlir::func::FuncOp"> {
  let summary = "Replace the scf.forall over units with one code copy per unit";
}
def AccelLowerTiles : Pass<"accel-lower-tiles", "mlir::func::FuncOp"> {
  let summary = "Turn 64x64x64 matmuls on memref views into accel tile operations";
  let dependentDialects = ["accel::AccelDialect"];
}
def AccelBlock : AccelModelPass<"accel-block", "mlir::func::FuncOp"> {
  let summary = "Register blocking: compute bm x bn output tiles per K loop";
}
def AccelPipeline : AccelModelPass<"accel-pipeline", "mlir::func::FuncOp"> {
  let summary = "Software-pipeline K loops so tile loads overlap multiply-adds";
}
def AccelInterleaveUnits : AccelModelPass<"accel-interleave-units", "mlir::func::FuncOp"> {
  let summary = "Fuse the units' K loops so their instruction streams interleave";
}
def AccelAssignRegisters : AccelModelPass<"accel-assign-registers", "mlir::func::FuncOp"> {
  let summary = "Assign matrix registers m0..m7 to tile values";
}
def AccelInsertWaits : Pass<"accel-insert-waits", "mlir::func::FuncOp"> {
  let summary = "Insert accel.wait before the CPU touches memory the coprocessor may be using";
}
def ConvertAccelToLLVM : AccelModelPass<"convert-accel-to-llvm", "mlir::ModuleOp"> {
  let summary = "Lower accel operations to .insn inline assembly or reference-model calls";
  let options = [Option<"modelPath", "model", "std::string", "\"accel-model.json\"", "Machine model">,
                 Option<"mode", "mode", "std::string", "\"insn\"", "insn or call">];
}
```

## Step 7: Build accel-opt

**Where:** Mac · **In:** the project · **Out:** `build/bin/accel-opt`

```sh
L=/usr/local/opt/llvm@22
cmake -G Ninja -S accel-opt -B accel-opt/build \
  -DMLIR_DIR=$L/lib/cmake/mlir -DLLVM_DIR=$L/lib/cmake/llvm \
  -DCMAKE_C_COMPILER=$L/bin/clang -DCMAKE_CXX_COMPILER=$L/bin/clang++
ninja -C accel-opt/build
```

`accel-opt` registers all upstream dialects and passes (as `mlir-opt` does) plus the `accel` dialect and the passes
above, so the whole flow in part 14 runs in one tool.
