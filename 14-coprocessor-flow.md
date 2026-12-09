# 14. The compiler flow with the coprocessor

Modifies the CPU flow of part 3 so that matmuls worth delegating run on the coprocessor of part 11, sharded across
its four units, with tile transfers hidden behind computation. Everything not delegated stays on the existing CPU
path.

The running example is [accel/offload-example.mlir](accel/offload-example.mlir): a 256×256×512 matmul, which the cost
model offloads, and the MLP's 4×16×8 matmul, which it keeps on the CPU. Llama-shaped matmuls (8×288×288) add padding,
shown in step 4.

| Step | Where | In | Out | Status |
|---|---|---|---|---|
| 1 | Mac | — | `mm.mlir` (two matmuls, unmarked) | Not yet run |
| 2 | Mac | `mm.mlir`, `accel-model.json` | `mm-1-marked.mlir` (= [offload-example.mlir](accel/offload-example.mlir)) | Output written by hand; pass not yet built |
| 3 | Mac | `offload-example.mlir`, [shard-schedule.mlir](accel/shard-schedule.mlir) | `mm-2-tiled.mlir` | Verified |
| 4 | Mac | [pad-example.mlir](accel/pad-example.mlir), [pad-schedule.mlir](accel/pad-schedule.mlir) | `qkv-2-padded.mlir` | Verified |
| 5 | Mac | `mm-2-tiled.mlir` | `mm-3-bufferized.mlir` | Verified |
| 6 | Mac | `mm-3-bufferized.mlir` | — (reading: tensors → memory) | Verified |
| 7 | Mac | `mm-3-bufferized.mlir` | `mm-4-units.mlir` (one code copy per unit) | Not yet run |
| 8 | Mac | `mm-4-units.mlir` | `mm-5-tiles.mlir` (accel tile operations) | Not yet run |
| 9 | Mac | `mm-5-tiles.mlir` | `mm-6-blocked.mlir` (1×2 register blocks) | Not yet run |
| 10 | Mac | `mm-6-blocked.mlir` | `mm-7-pipelined.mlir` (loads one K step ahead) | Not yet run |
| 11 | Mac | `mm-7-pipelined.mlir` | `mm-8-interleaved.mlir` (units' streams interleaved) | Not yet run |
| 12 | Mac | `mm-8-interleaved.mlir` | `mm-9-registers.mlir` (m0–m7 assigned) | Not yet run; target stream verified ([test_stream.c](accel/test_stream.c)) |
| 13 | Mac | `mm-9-registers.mlir` | `mm-10-waits.mlir` | Not yet run |
| 14 | Mac | `mm-10-waits.mlir` | `mm-11-cpu-loops.mlir` (CPU work lowered to loops) | Not yet run |
| 15 | Mac | `mm-11-cpu-loops.mlir` | `mm-12-insn.mlir` or `mm-12-call.mlir` | Not yet run; call form verified ([lowered-call-example.mlir](accel/lowered-call-example.mlir)) |
| 16 | Mac | `mm-12-*.mlir` | `mm-insn.ll` / `mm-call.ll`, then objects | Verified on the hand-written forms |
| 17 | Mac | `mm-call-x86-mac.o`, `accel_ref.c`, a driver | test executable; printed error | Verified on the hand-written form |

`A` = `accel-opt/build/bin/accel-opt` (part 13); `M=/usr/local/opt/llvm@22/bin`. Steps 3–6 run with stock `mlir-opt`
today.

## Step 1: The input

**Where:** Mac · **In:** — · **Out:** `mm.mlir`

```mlir
func.func @two(%A: tensor<256x512xf32>, %B: tensor<512x256xf32>, %C: tensor<256x256xf32>,
               %x: tensor<4x8xf32>, %w: tensor<8x16xf32>, %z: tensor<4x16xf32>) -> (tensor<256x256xf32>, tensor<4x16xf32>) {
  %big = linalg.matmul ins(%A, %B : tensor<256x512xf32>, tensor<512x256xf32>) outs(%C : tensor<256x256xf32>) -> tensor<256x256xf32>
  %small = linalg.matmul ins(%x, %w : tensor<4x8xf32>, tensor<8x16xf32>) outs(%z : tensor<4x16xf32>) -> tensor<4x16xf32>
  return %big, %small : tensor<256x256xf32>, tensor<4x16xf32>
}
```

In the real flow this is torch-mlir's output (part 8), still on tensors.

## Step 2: Decide what to offload

**Where:** Mac · **In:** `mm.mlir`, `accel-model.json` · **Out:** `mm-1-marked.mlir`

```sh
$A mm.mlir --accel-offload="model=accel-model.json" -o mm-1-marked.mlir
```

The pass runs part 13's cost functions on every matmul with static shapes and marks the winners:

```cpp
void AccelOffloadPass::runOnOperation() {
  FailureOr<AccelModel> model = AccelModel::load(modelPath);
  if (failed(model))
    return signalPassFailure();
  MLIRContext *ctx = &getContext();
  getOperation().walk([&](linalg::MatmulOp mm) {
    auto lhs = cast<ShapedType>(mm.getDpsInputs()[0].getType());
    auto rhs = cast<ShapedType>(mm.getDpsInputs()[1].getType());
    if (!lhs.hasStaticShape() || !rhs.hasStaticShape())
      return;
    int64_t M = lhs.getDimSize(0), K = lhs.getDimSize(1), N = rhs.getDimSize(1);
    std::optional<AccelPlan> plan = bestPlan(*model, M, N, K);
    if (!plan)
      return;                                           // cheaper on the CPU
    Builder b(ctx);
    mm->setAttr("accel.offload", UnitAttr::get(ctx));
    mm->setAttr("accel.plan", b.getDictionaryAttr({
        b.getNamedAttr("units", b.getDenseI64ArrayAttr(unitGrid(*model, M, N))),
        b.getNamedAttr("block", b.getDenseI64ArrayAttr({plan->bm, plan->bn})),
        b.getNamedAttr("stages", b.getI64IntegerAttr(plan->stages))}));
  });
}
```

`unitGrid` factors the unit count to fit the output: 4 units on a 4×4 grid of 64×64 tiles gives `[2, 2]`, each unit
owning a 128×128 quarter.

The output, [offload-example.mlir](accel/offload-example.mlir), is written by hand until the pass exists:

```mlir
%big = linalg.matmul {accel.offload, accel.plan = {units = [2, 2], block = [1, 2], stages = 2}} ins(...) outs(...)
%small = linalg.matmul ins(...) outs(...)
```

There are two attributes because the transform dialect's `structured.match ... attributes {accel.offload}` compares
attribute **values**: a unit attribute matches by presence, a dictionary wouldn't.

## Step 3: Shard across units and tile to 64×64×64

**Where:** Mac · **In:** `offload-example.mlir`, `shard-schedule.mlir` · **Out:** `mm-2-tiled.mlir`

```sh
cd /Users/pitaman/sand/llvm/mlir-tutorial/accel
$M/mlir-opt offload-example.mlir \
  --transform-preload-library=transform-library-paths=shard-schedule.mlir --transform-interpreter \
  --canonicalize --cse -o mm-2-tiled.mlir
```

The schedule, [shard-schedule.mlir](accel/shard-schedule.mlir):

```mlir
%mm = transform.structured.match ops{["linalg.matmul"]} attributes {accel.offload} in %root
    : (!transform.any_op) -> !transform.any_op
%per_unit, %units = transform.structured.tile_using_forall %mm num_threads [2, 2]
    : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
%tile, %li, %lj, %lk = transform.structured.tile_using_for %per_unit tile_sizes [64, 64, 64]
    : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
```

The result, abridged:

```mlir
scf.forall (%u0, %u1) in (2, 2) shared_outs(%c = %C) {             // one iteration per unit
  ... 128x512 slice of A, 512x128 slice of B, 128x128 slice of C ...
  scf.for %i = 0 to 128 step 64 {                                   // output tile rows
    scf.for %j = 0 to 128 step 64 {                                 // output tile columns
      scf.for %k = 0 to 512 step 64 {                               // K steps
        %t = linalg.matmul {accel.offload, accel.plan = ...} ins(64x64, 64x64) outs(64x64)
```

- Only the marked matmul is tiled; the 4×16×8 one is untouched and goes down the CPU path.
- The marks survive tiling, so later passes find the 64×64×64 matmuls by them.
- `num_threads [2, 2]` gives one `scf.forall` iteration per unit. For outputs with more blocks than units, tile the
  forall by blocks instead (`tile_sizes [64, 64]`, as in step 4) and let step 7 deal the blocks to units round-robin.
- In `accel-opt`, the offload pass can apply this schedule itself, with tile sizes and the unit grid taken from
  `accel.plan` (C++: `scf::tileUsingSCF` with the forall loop type).

## Step 4: Pad partial tiles

**Where:** Mac · **In:** `pad-example.mlir`, `pad-schedule.mlir` · **Out:** `qkv-2-padded.mlir`

Llama's matmuls (8×288 by 288×288) aren't multiples of 64. The coprocessor only handles full tiles, so the edge tiles
are padded with zeros:

```sh
$M/mlir-opt pad-example.mlir \
  --transform-preload-library=transform-library-paths=pad-schedule.mlir --transform-interpreter \
  --canonicalize --cse -o qkv-2-padded.mlir
```

The schedule tiles by output block, then pads each 64×64×64 matmul:

```mlir
%blk, %forall = transform.structured.tile_using_forall %mm tile_sizes [64, 64] ...
%tile, %lk = transform.structured.tile_using_for %blk tile_sizes [0, 0, 64] ...
%padded, %pad, %copy = transform.structured.pad %tile pad_to_multiple_of [64, 64, 64]
    {padding_values = [0.0 : f32, 0.0 : f32, 0.0 : f32], padding_dimensions = [0, 1, 2]} ...
```

The output has `scf.forall ... in (5)`: five 64-column blocks (the last one 32 wide), and `tensor.pad` operations that
extend 8 rows to 64 and the 32-wide edges to 64. Padding with zeros leaves the product unchanged. The cost model in
part 13 counts the padded size, which is why it still chooses to offload.

A cheaper alternative for the weights: pad them once ahead of time (they're constants), so only the activations need
padding at run time.

## Step 5: Bufferize

**Where:** Mac · **In:** `mm-2-tiled.mlir` · **Out:** `mm-3-bufferized.mlir`

```sh
$M/mlir-opt mm-2-tiled.mlir \
  --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" \
  --cse --canonicalize -o mm-3-bufferized.mlir
```

`--cse` before `--canonicalize` matters: bufferization leaves `memref.copy` operations that copy a view onto an
identical view, and only after CSE merges the two views does canonicalization see a self-copy and delete it.

## Step 6: How tensors became memory

**Where:** Mac · **In:** `mm-3-bufferized.mlir` · **Out:** —

The innermost loop of `mm-3-bufferized.mlir`:

```mlir
scf.for %k = %c0 to %c512 step %c64 {
  %a = memref.subview %Aq[%i, %k] [64, 64] [1, 1] : memref<128x512xf32, strided<[512, 1], offset: ?>> to memref<64x64xf32, strided<[512, 1], offset: ?>>
  %b = memref.subview %Bq[%k, %j] [64, 64] [1, 1] : memref<512x128xf32, strided<[256, 1], offset: ?>> to memref<64x64xf32, strided<[256, 1], offset: ?>>
  %c = memref.subview %Cq[%i, %j] [64, 64] [1, 1] : memref<128x128xf32, strided<[256, 1], offset: ?>> to memref<64x64xf32, strided<[256, 1], offset: ?>>
  linalg.matmul ins(%a, %b : ...) outs(%c : ...)
}
```

The chain from tensors to coprocessor registers:

| Level | A tile is | Produced by |
|---|---|---|
| Tensor | `tensor<64x64xf32>`, a value | tiling (step 3) |
| Memory | `memref<64x64xf32, strided<[512, 1], offset: ?>>`: a **view** into A's buffer, no copy. Row stride 512 elements (2048 bytes), offset computed at run time | bufferization (step 5) |
| Global memory | Function arguments stay the caller's buffers. **Weights** (constants in the Llama model) become `memref.global` constants in the binary's read-only data, and `memref.get_global` gives a memref of them | bufferization |
| Register | `!accel.tile<64, 64, f32>`, loaded from the view with `ld base, stride` | step 8 |
| Physical register | `m2` on unit 0 | step 12 |
| Instruction operands | `base` = aligned pointer + offset × 4, `stride` = row stride × 4 | step 15 |

The `ld` instruction takes a row stride, so tiles can be loaded straight out of the row-major matrix. With a
coprocessor that only loads contiguous 16 KiB blocks, you'd add a layout step before tiling: `linalg.pack` rearranges
a matrix into 64×64 tiles stored contiguously. IREE calls this data tiling. For weights, packing is done once at
compile time.

## Step 7: Give each unit its own code

**Where:** Mac · **In:** `mm-3-bufferized.mlir` · **Out:** `mm-4-units.mlir`

```sh
$A mm-3-bufferized.mlir --accel-distribute-units="model=accel-model.json" -o mm-4-units.mlir
```

The unit number is encoded in the instruction, so it must be a constant. This pass replaces the `scf.forall` over
units with one copy of its body per unit, with the forall's induction variables replaced by constants and the copy
marked with its unit:

```mlir
scf.for %i = %c0 to %c128 step %c64 {        // unit 0: rows 0-127, columns 0-127
  ...
} {accel.unit = 0 : i64}
scf.for %i = %c0 to %c128 step %c64 {        // unit 1: rows 0-127, columns 128-255
  ...
} {accel.unit = 1 : i64}
...
```

Implementation: for each `scf.forall` whose body contains marked matmuls, clone the body once per iteration with an
`IRMapping` from the induction variables to `arith.constant`s, and set `accel.unit` on each clone's outer loop. With
more blocks than units, wrap the clones in a loop over waves: wave `w` gives block `w·units + u` to unit `u`.

## Step 8: Lower tile matmuls to accel operations

**Where:** Mac · **In:** `mm-4-units.mlir` · **Out:** `mm-5-tiles.mlir`

```sh
$A mm-4-units.mlir --loop-invariant-code-motion --accel-lower-tiles -o mm-5-tiles.mlir
```

`--loop-invariant-code-motion` (upstream) first hoists the C view out of the K loop: it doesn't depend on `%k`, but
bufferization left it inside. The pattern then rewrites each K loop whose body is one marked 64×64×64 matmul:

```cpp
struct LowerTileKLoop : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(scf::ForOp kLoop, PatternRewriter &rewriter) const override {
    auto matmuls = kLoop.getBody()->getOps<linalg::MatmulOp>();
    if (!llvm::hasSingleElement(matmuls))
      return failure();
    linalg::MatmulOp mm = *matmuls.begin();
    if (!mm->hasAttr("accel.offload") || !mm.hasPureBufferSemantics())
      return failure();
    Value cView = mm.getDpsInits()[0];
    if (!kLoop.isDefinedOutsideOfLoop(cView))
      return failure();                                  // C must be the same tile for every k
    IntegerAttr unit = enclosingUnit(kLoop);             // from accel.unit (step 7)
    Location loc = kLoop.getLoc();
    auto tileTy = accel::TileType::get(getContext(), 64, 64, rewriter.getF32Type());

    // C tile: loaded once before the loop (tile_zero instead if C came from a zero fill).
    rewriter.setInsertionPoint(kLoop);
    Value acc0 = accel::TileLoadOp::create(rewriter, loc, tileTy, unit, cView);

    auto newLoop = scf::ForOp::create(rewriter, loc, kLoop.getLowerBound(), kLoop.getUpperBound(),
        kLoop.getStep(), ValueRange{acc0},
        [&](OpBuilder &b, Location l, Value k, ValueRange iter) {
          IRMapping map;
          map.map(kLoop.getInductionVar(), k);
          for (Operation &op : kLoop.getBody()->without_terminator())
            if (&op != mm.getOperation())
              b.clone(op, map);                          // the A and B subviews
          Value a = accel::TileLoadOp::create(b, l, tileTy, unit, map.lookup(mm.getDpsInputs()[0]));
          Value bt = accel::TileLoadOp::create(b, l, tileTy, unit, map.lookup(mm.getDpsInputs()[1]));
          Value r = accel::TileMmaOp::create(b, l, tileTy, unit, iter[0], a, bt);
          scf::YieldOp::create(b, l, r);
        });
    accel::TileStoreOp::create(rewriter, loc, unit, newLoop.getResult(0), cView);
    rewriter.eraseOp(kLoop);
    return success();
  }
};
```

(`OpTy::create(builder, ...)` is the LLVM 22 style; older versions write `builder.create<OpTy>(...)`. The
`enclosingUnit` helper walks up to the loop with `accel.unit`.)

Expected output for one 64×64 output tile on unit 0:

```mlir
%cv = memref.subview %Cq[%i, %j] [64, 64] [1, 1] : ... to memref<64x64xf32, strided<[256, 1], offset: ?>>
%c_in = accel.tile_load unit(0) %cv : memref<64x64xf32, strided<[256, 1], offset: ?>> -> !accel.tile<64, 64, f32>
%c_out = scf.for %k = %c0 to %c512 step %c64 iter_args(%acc = %c_in) -> (!accel.tile<64, 64, f32>) {
  %av = memref.subview %Aq[%i, %k] [64, 64] [1, 1] : ... to memref<64x64xf32, strided<[512, 1], offset: ?>>
  %bv = memref.subview %Bq[%k, %j] [64, 64] [1, 1] : ... to memref<64x64xf32, strided<[256, 1], offset: ?>>
  %a = accel.tile_load unit(0) %av : memref<64x64xf32, strided<[512, 1], offset: ?>> -> !accel.tile<64, 64, f32>
  %b = accel.tile_load unit(0) %bv : memref<64x64xf32, strided<[256, 1], offset: ?>> -> !accel.tile<64, 64, f32>
  %r = accel.tile_mma unit(0) %acc, %a, %b : !accel.tile<64, 64, f32>
  scf.yield %r : !accel.tile<64, 64, f32>
}
accel.tile_store unit(0) %c_out, %cv : !accel.tile<64, 64, f32>, memref<64x64xf32, strided<[256, 1], offset: ?>>
```

The accumulator now stays in a register for the whole K loop; it's loaded and stored once instead of every step.

## Step 9: Register blocking

**Where:** Mac · **In:** `mm-5-tiles.mlir` · **Out:** `mm-6-blocked.mlir`

```sh
$A mm-5-tiles.mlir --accel-block="model=accel-model.json" -o mm-6-blocked.mlir
```

With `block = [1, 2]`, each K loop computes two output tiles side by side, so each A tile loaded is used twice. The
pass unroll-and-jams the `j` loop by 2: the `j` step becomes 128 and the K loop body holds both columns' work:

```mlir
%c_out:2 = scf.for %k = %c0 to %c512 step %c64 iter_args(%acc0 = %c_in0, %acc1 = %c_in1) -> (!accel.tile<64, 64, f32>, !accel.tile<64, 64, f32>) {
  %a  = accel.tile_load unit(0) %av  : ... -> !accel.tile<64, 64, f32>
  %b0 = accel.tile_load unit(0) %bv0 : ... -> !accel.tile<64, 64, f32>
  %b1 = accel.tile_load unit(0) %bv1 : ... -> !accel.tile<64, 64, f32>
  %r0 = accel.tile_mma unit(0) %acc0, %a, %b0 : !accel.tile<64, 64, f32>
  %r1 = accel.tile_mma unit(0) %acc1, %a, %b1 : !accel.tile<64, 64, f32>
  scf.yield %r0, %r1 : !accel.tile<64, 64, f32>, !accel.tile<64, 64, f32>
}
```

Per K step: 3 loads (396 cycles on the DMA engine) and 2 multiply-adds (512 cycles on the MMA engine), so the
computation can hide the loads once step 10 overlaps them. Upstream has unroll-and-jam for `affine` loops
(`affine::loopUnrollJamByFactor`); for `scf.for`, check `mlir/Dialect/SCF/Utils/Utils.h` in your LLVM version, or
clone the body with an `IRMapping` per column.

## Step 10: Software pipelining: hide load latency

**Where:** Mac · **In:** `mm-6-blocked.mlir` · **Out:** `mm-7-pipelined.mlir`

```sh
$A mm-6-blocked.mlir --accel-pipeline="model=accel-model.json" -o mm-7-pipelined.mlir
```

The loads for step `k + 1` must be issued before the multiply-adds of step `k`, so the DMA engine fetches the next
tiles while the MMA engine computes. Upstream MLIR's loop pipeliner does the restructuring; the pass only supplies
the schedule, from the cost function `pipelineStages` (part 13, step 5):

```cpp
scf::PipeliningOption options;
options.getScheduleFn = [](scf::ForOp loop, std::vector<std::pair<Operation *, unsigned>> &schedule) {
  for (Operation &op : loop.getBody()->without_terminator()) {
    bool isLoad = isa<accel::TileLoadOp, memref::SubViewOp>(op);
    schedule.push_back({&op, isLoad ? 0u : 1u});     // stage 0: loads; stage 1: multiply-adds
  }
};
FailureOr<scf::ForOp> pipelined = scf::pipelineForLoop(rewriter, kLoop, options);
```

The pipeliner emits a **prologue** (the first step's loads), a **kernel loop** whose body loads step `k + 1` and
multiplies step `k`, and an **epilogue** (the last step's multiply-adds). The tiles loaded for the next step become
extra loop-carried values:

```mlir
// prologue: loads for k = 0
%a_0 = accel.tile_load ...   %b0_0 = accel.tile_load ...   %b1_0 = accel.tile_load ...
%res:5 = scf.for %k = %c0 to %c448 step %c64
    iter_args(%acc0 = %c_in0, %acc1 = %c_in1, %a = %a_0, %b0 = %b0_0, %b1 = %b1_0) -> (...) {
  %a_n  = accel.tile_load unit(0) %av_next  : ...      // stage 0 of k + 1
  %b0_n = accel.tile_load unit(0) %bv0_next : ...
  %b1_n = accel.tile_load unit(0) %bv1_next : ...
  %r0 = accel.tile_mma unit(0) %acc0, %a, %b0 : ...    // stage 1 of k
  %r1 = accel.tile_mma unit(0) %acc1, %a, %b1 : ...
  scf.yield %r0, %r1, %a_n, %b0_n, %b1_n : ...
}
// epilogue: multiply-adds for the last k
```

Within the loop body, 8 tiles are alive at once: 2 accumulators, the current A and two B tiles, and the next A and two
B tiles. That's the `bm·bn + 2·(bm + bn)` the cost function checked.

One problem remains for register assignment: `%a_n` is yielded and becomes next iteration's `%a`, but both are alive
at the same time, so they need different registers, yet a loop-carried value must stay in one register across the
back edge. Two fixes:

- **Unroll by 2** (modulo variable expansion): even steps load into one register set, odd steps into the other, so
  each value has a fixed register. This pass does that.
- **Insert `tile_move`** to copy the next tiles into the current registers at the end of each iteration. Simpler,
  but each move occupies the MMA engine for 16 cycles.

## Step 11: Interleave the units

**Where:** Mac · **In:** `mm-7-pipelined.mlir` · **Out:** `mm-8-interleaved.mlir`

```sh
$A mm-7-pipelined.mlir --accel-interleave-units="model=accel-model.json" -o mm-8-interleaved.mlir
```

After step 7, the four units' code runs one after another. The core would issue unit 0's whole loop first, fill its
16-entry queue, and stall, while units 1–3 sit idle. This pass fuses the four units' K loops, which have the same trip
count, into one loop whose body issues one step for each unit in turn:

```
for each K step:
  unit 0: 3 loads, 2 multiply-adds
  unit 1: 3 loads, 2 multiply-adds
  unit 2: ...
  unit 3: ...
```

The queue-depth check is a second scheduling cost function. One K step issues `bm + bn + bm·bn` = 5 instructions per
unit, and the unit takes 512 cycles to execute them. Issuing 20 instructions every 512 cycles keeps the core far from
saturated, and with the loads one step ahead, at most about 10 instructions sit in a unit's queue, within its 16
entries. With a deeper queue requirement, the pass would issue fewer units per wave.

Upstream has a helper for fusing sibling `scf.for` loops in recent versions (`fuseIndependentSiblingForLoops` in
`mlir/Dialect/SCF/Utils/Utils.h`); the loops are independent because they touch different units' registers and
different parts of C.

## Step 12: Assign matrix registers

**Where:** Mac · **In:** `mm-8-interleaved.mlir` · **Out:** `mm-9-registers.mlir`

```sh
$A mm-8-interleaved.mlir --accel-assign-registers="model=accel-model.json" -o mm-9-registers.mlir
```

After unrolling by 2 in step 10, every tile value has a fixed role, so assignment is a linear scan per unit in program
order: give each new tile value a free register, free it after its last use, and give a loop result and its
iteration argument the same register. If more than 8 are needed at once, the pass fails, since steps 9 and 10 chose
blocks the cost function already proved fit. The pass records each assignment as an `accel.mreg` attribute on the
operation that defines the tile.

The resulting instruction stream, for one block on each unit (unit `u`, rows `i0`, columns `j0` and `j0 + 64`):

| Phase | Instructions (per unit, units interleaved) | Registers |
|---|---|---|
| Prologue | `ld m0 ← C[i0, j0]`; `ld m1 ← C[i0, j0+64]` (or `zero m0`; `zero m1` when C comes from a zero fill); `ld m2 ← A[i0, 0]`; `ld m4 ← B[0, j0]`; `ld m6 ← B[0, j0+64]` | m0, m1: accumulators |
| Loop, even half (k) | `ld m3 ← A[i0, k+1]`; `ld m5 ← B[k+1, j0]`; `ld m7 ← B[k+1, j0+64]`; `mma m0 += m2·m4`; `mma m1 += m2·m6` | loads into the odd set while the even set computes |
| Loop, odd half (k+1) | `ld m2 ← A[i0, k+2]`; `ld m4 …`; `ld m6 …` (skipped on the last pass); `mma m0 += m3·m5`; `mma m1 += m3·m7` | and the reverse |
| End | `st m0 → C[i0, j0]`; `st m1 → C[i0, j0+64]` | |

This stream, for the whole 256×256×512 matmul on 4 units, is in [accel/test_stream.c](accel/test_stream.c), written
against the reference model, with C starting at zero (the `zero` form). It computes the exact result (maximum error
0):

```sh
cd /Users/pitaman/sand/llvm/mlir-tutorial/accel
clang -O2 accel_ref.c test_stream.c -o test_stream && ./test_stream     # → max error 0
``` Use it as the expected output when
testing the passes: lowering `mm-9-registers.mlir` in call mode (step 15) should make the same sequence of calls.

A load into `m2` for step `k + 2` is issued after the multiply-add that reads `m2` for step `k`. The unit's scoreboard
holds the load until that read is done; the odd-set loads already in flight keep the DMA engine busy meanwhile.

## Step 13: Insert waits

**Where:** Mac · **In:** `mm-9-registers.mlir` · **Out:** `mm-10-waits.mlir`

```sh
$A mm-9-registers.mlir --accel-insert-waits -o mm-10-waits.mlir
```

The core continues as soon as it has issued the stores, so the result in C isn't there yet. The pass walks forward
from each `tile_store` and inserts `accel.wait unit(u)` immediately before the first operation that isn't on unit `u`
and may access the stored memory, according to MLIR's memory-effect interfaces. It does the same for memory that a
`tile_load` reads and that the CPU later overwrites. Function returns count as accessing everything, since the caller
may read the result.

Placing waits as late as possible is the second level of latency hiding: CPU work that doesn't touch C runs while the
coprocessor finishes. In the example, the 4×16×8 matmul on the CPU doesn't touch C, so it runs before the waits and
overlaps with the coprocessor. In the Llama model, the CPU can compute the next layer's RMSNorm statistics while the
coprocessor computes the current projections, if the graph allows it.

Because `accel.wait` declares reads and writes of all memory, no later pass moves memory operations across it.

## Step 14: Lower the CPU work

**Where:** Mac · **In:** `mm-10-waits.mlir` · **Out:** `mm-11-cpu-loops.mlir`

```sh
$A mm-10-waits.mlir --convert-linalg-to-loops -o mm-11-cpu-loops.mlir
```

The same pass as part 3's step 4. It only touches remaining `linalg` operations (the CPU's 4×16×8 matmul, the Llama
model's elementwise operations); the `accel` operations pass through.

## Step 15: Lower accel operations to instructions or calls

**Where:** Mac · **In:** `mm-11-cpu-loops.mlir` · **Out:** `mm-12-insn.mlir` or `mm-12-call.mlir`

```sh
$A mm-11-cpu-loops.mlir --convert-accel-to-llvm="model=accel-model.json mode=insn" -o mm-12-insn.mlir   # for RISC-V
$A mm-11-cpu-loops.mlir --convert-accel-to-llvm="model=accel-model.json mode=call" -o mm-12-call.mlir   # for testing anywhere
```

For each `tile_load` or `tile_store`, the pass computes the byte address and byte row stride of its memref view:

```mlir
%base, %off, %sz:2, %st:2 = memref.extract_strided_metadata %v
    : memref<64x64xf32, strided<[?, 1], offset: ?>> -> memref<f32>, index, index, index, index, index
%p = memref.extract_aligned_pointer_as_index %v : memref<64x64xf32, strided<[?, 1], offset: ?>> -> index
%offb = arith.muli %off, %c4 : index
%addr = arith.addi %p, %offb : index
%strideb = arith.muli %st#0, %c4 : index
%a = arith.index_cast %addr : index to i64
%s = arith.index_cast %strideb : index to i64
```

Then, depending on `mode`:

- **`insn`:** an inline-assembly `.insn` built from the model, with `rd` = unit · 8 + register (as in part 12, step 7):

  ```mlir
  llvm.inline_asm has_side_effects ".insn r 0x0b, 0, 0, x12, $0, $1", "r,r,~{memory}" %a, %s : (i64, i64) -> ()
  ```

  In C++, build the string from `model.funct3["ld"]`, the unit and the `accel.mreg` attribute with `llvm::formatv`,
  and create an `LLVM::InlineAsmOp`.
- **`call`:** a call to the reference model, with unit and register as constants:

  ```mlir
  func.call @accel_ld(%unit, %mreg, %a, %s) : (i64, i64, i64, i64) -> ()
  ```

`tile_mma`, `tile_zero`, `tile_move` and `wait` have no memory operands and become one `.insn` or one call each.
Finally, every value of type `!accel.tile` is erased, including loop iteration arguments and results: after step 12
each tile lives in a known register, so it has no run-time representation on the core.

[accel/lowered-call-example.mlir](accel/lowered-call-example.mlir) shows the call-mode output for a 128×128×128
matmul on one unit, written by hand.

## Step 16: Translate and compile

**Where:** Mac · **In:** `mm-12-insn.mlir` or `mm-12-call.mlir` · **Out:** LLVM IR, then an object file

```sh
$M/mlir-opt mm-12-call.mlir --pass-pipeline='builtin.module(
  expand-strided-metadata, lower-affine, convert-scf-to-cf, finalize-memref-to-llvm,
  convert-math-to-llvm, convert-arith-to-llvm, convert-index-to-llvm, convert-cf-to-llvm,
  convert-func-to-llvm, reconcile-unrealized-casts)' -o mm-13-call-llvm.mlir
$M/mlir-translate --mlir-to-llvmir mm-13-call-llvm.mlir -o mm-call.ll
$M/llc -O2 -filetype=obj mm-call.ll -o mm-call-x86-mac.o                       # test on this Mac

# the insn form, for the RISC-V target
$M/llc -O2 -mtriple=riscv64-unknown-linux-gnu -mattr=+m,+a,+f,+d,+c -target-abi=lp64d \
  -filetype=obj mm-insn.ll -o mm-insn-rv-linux.o
```

This is part 3's step 5 pipeline **without `llvm-request-c-wrappers`**. That pass would also wrap the external
`accel_*` declarations, turning the calls into calls to nonexistent `_mlir_ciface_accel_ld` and so on. Mark the
functions the driver calls with `attributes {llvm.emit_c_interface}` instead.

To try it now on the hand-written example:

```sh
cd /Users/pitaman/sand/llvm/mlir-tutorial/accel
$M/mlir-opt lowered-call-example.mlir --pass-pipeline='builtin.module(
  expand-strided-metadata, lower-affine, convert-scf-to-cf, finalize-memref-to-llvm,
  convert-math-to-llvm, convert-arith-to-llvm, convert-index-to-llvm, convert-cf-to-llvm,
  convert-func-to-llvm, reconcile-unrealized-casts)' -o lowered-llvm.mlir
$M/mlir-translate --mlir-to-llvmir lowered-llvm.mlir -o lowered.ll
$M/llc -O2 -filetype=obj lowered.ll -o lowered-x86-mac.o
```

## Step 17: Link with the reference model and run

**Where:** Mac · **In:** the object from step 16, [accel_ref.c](accel/accel_ref.c), a driver · **Out:** test
executable; printed error

For the hand-written example, with [lowered_call_driver.c](accel/lowered_call_driver.c), which fills A, B and a
nonzero C, calls `@mm`, and compares against a plain C matmul:

```sh
clang -O2 lowered_call_driver.c accel_ref.c lowered-x86-mac.o -o lowered-x86-mac
./lowered-x86-mac        # → max error 0
```

On this Mac (macOS 26 with Xcode 15.4) the linker warns that the object "was built for newer 'macOS' version (26.0)
than being linked (14.5)": `llc` targets the running OS, Xcode 15.4's SDK is older. It's harmless; pass
`-mtriple=x86_64-apple-macosx14.0` to `llc` to silence it.

The `.insn` form needs a simulator that implements the coprocessor (part 12, step 11). The reference-model form tests
everything else: tiling, padding, register assignment and address arithmetic, on any machine.
