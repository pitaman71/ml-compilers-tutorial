# 12. Coprocessor instructions: from the model to machine code

The machine model ([accel/accel.toml](accel/accel.toml)) is the single source of truth for encodings and resources.
This part derives three ways of emitting the instructions:

1. **LLVM backend support**, generated from the model: assembler, disassembler and scheduler know the instructions.
   Needs your own LLVM build.
2. **Inline assembly with `.insn`**: no LLVM changes. Works with Homebrew's LLVM today.
3. **A C reference model**: one C function per instruction, so generated code can be tested on any CPU before a
   simulator or hardware exists.

| Step | Where | In | Out | Status |
|---|---|---|---|---|
| 1 | Mac | `accel.toml` | `generated/RISCVInstrInfoXAccel.td`, `generated/RISCVSchedXAccel.td`, `generated/accel-model.json` | Verified |
| 2 | Mac | LLVM source checkout | `RISCVFeatures.td` with an `XAccel` feature | Not yet run |
| 3 | Mac | `generated/RISCVInstrInfoXAccel.td`, LLVM source | `RISCVInstrInfo.td` including it | Not yet run |
| 4 | Mac | `generated/RISCVSchedXAccel.td`, LLVM source | your core's scheduling model including it | Not yet run |
| 5 | Mac | LLVM source | intrinsics and selection patterns (optional) | Not yet run |
| 6 | Mac | patched LLVM source | rebuilt `llc`, `llvm-mc`, `llvm-objdump` | Not yet run |
| 7 | Mac | `insn.mlir` | `insn.ll` | Verified |
| 8 | Mac | `insn.ll` | `insn.o` (RISC-V object with coprocessor instructions) | Verified |
| 9 | Mac | `insn.o` | disassembly | Verified |
| 10 | Mac | `accel_ref.c`, `test_ref.c` | `test_ref` | Verified |
| 11 | Mac | `test_ref` | printed maximum error | Verified |

```sh
cd /Users/pitaman/sand/llvm/mlir-tutorial/accel
M=/usr/local/opt/llvm@22/bin
```

## Step 1: Generate LLVM and MLIR inputs from the model

**Where:** Mac · **In:** `accel.toml` · **Out:** `generated/RISCVInstrInfoXAccel.td`, `generated/RISCVSchedXAccel.td`,
`generated/accel-model.json`

```sh
python3 gen_accel.py accel.toml generated
```

[gen_accel.py](accel/gen_accel.py) writes:

- **`RISCVInstrInfoXAccel.td`:** one TableGen instruction definition per model instruction, with its encoding:

  ```tablegen
  class AccelInst<bits<3> funct3, dag ins, string opcodestr, string argstr>
      : RVInst<(outs), ins, opcodestr, argstr, [], InstFormatR> {
    bits<2> unit;
    bits<3> md;
    bits<5> rs1 = 0;
    bits<5> rs2 = 0;
    let Inst{31-25} = 0;
    let Inst{24-20} = rs2;
    let Inst{19-15} = rs1;
    let Inst{14-12} = funct3;
    let Inst{11-10} = unit;
    let Inst{9-7} = md;
    let Inst{6-0} = 0x0b;
    let hasSideEffects = 1;
  }

  let Predicates = [HasVendorXAccel], DecoderNamespace = "XAccel" in {
    // md += ma * mb (64x64x64)
    def ACCEL_MMA : AccelInst<3, (ins AccelUnit:$unit, AccelMReg:$md, AccelMReg:$rs1, AccelMReg:$rs2),
        "accel.mma", "u$unit, m$md, m$rs1, m$rs2">,
        Sched<[WriteAccelMma]> {  }
    ...
  }
  ```

  The instructions have no outputs in LLVM's sense: matrix registers aren't LLVM registers (step 5 discusses that
  choice), so they're encoded as small immediates. `hasSideEffects`, `mayLoad` and `mayStore` stop LLVM from deleting
  or reordering them.
- **`RISCVSchedXAccel.td`:** scheduling resources. Each instruction costs the core one cycle on an issue port:

  ```tablegen
  def AccelIssuePort : ProcResource<1>;   // one coprocessor instruction issued per cycle
  def WriteAccelMma : SchedWrite;
  def : WriteRes<WriteAccelMma, [AccelIssuePort]> { let Latency = 1; }   // coprocessor latency 256 cycles on the mma engine
  ```

  The 256-cycle latency is deliberately **not** given to LLVM. No core register waits for a coprocessor result, so
  LLVM's scheduler has nothing to hide it behind. Latency hiding happens in MLIR, which knows which tiles depend on
  which (part 14, steps 9–11). LLVM's model only needs the issue cost, so it doesn't pack coprocessor instructions so
  densely that they stall the core.
- **`accel-model.json`:** the same model in JSON, which the MLIR passes read with LLVM's JSON parser
  (`llvm/Support/JSON.h`). Reading the model at compile time means changing a latency needs no rebuild of the MLIR
  tool.

## Step 2: Declare the extension in LLVM

**Where:** Mac · **In:** LLVM source checkout · **Out:** `llvm/lib/Target/RISCV/RISCVFeatures.td` with an `XAccel`
feature

Add a vendor extension next to the existing ones (search for `FeatureVendorX` in that file) and copy the form your
checkout uses. In recent LLVM it looks like:

```tablegen
def FeatureVendorXAccel : RISCVExtension<1, 0, "Accel matrix coprocessor">;
def HasVendorXAccel : Predicate<"Subtarget->hasVendorXAccel()">,
                      AssemblerPredicate<(all_of FeatureVendorXAccel), "'XAccel' (Accel matrix coprocessor)">;
```

The `RISCVExtension` parameters have changed between LLVM versions, which is why copying a neighbouring definition is
safer than copying this one.

## Step 3: Include the generated instruction definitions

**Where:** Mac · **In:** `generated/RISCVInstrInfoXAccel.td` · **Out:** `llvm/lib/Target/RISCV/RISCVInstrInfo.td`
including it

Copy the generated file into `llvm/lib/Target/RISCV/` and add `include "RISCVInstrInfoXAccel.td"` next to the other
vendor includes at the end of `RISCVInstrInfo.td`. Check that `RISCVUImmOp` and `InstFormatR` exist under those names
in your checkout; adjust the generator if not. The disassembler also needs the `XAccel` decoder namespace added to the
list in `RISCVDisassembler.cpp`, as the other vendor extensions are.

## Step 4: Include the scheduling resources

**Where:** Mac · **In:** `generated/RISCVSchedXAccel.td` · **Out:** your core's `SchedMachineModel` including it

Include the file inside the scheduling model of the core that hosts the coprocessor, for example a copy of
`RISCVSchedSiFive7.td` for your core. Other cores' models need `UnsupportedFeatures = [HasVendorXAccel]`, or the
build fails because they don't define the new `SchedWrite`s.

## Step 5 (optional): Intrinsics and register modelling

**Where:** Mac · **In:** LLVM source · **Out:** intrinsic definitions and selection patterns

Steps 2–4 teach the assembler and disassembler the instructions. For the compiler to emit them without inline
assembly, add one LLVM intrinsic per instruction (in `llvm/include/llvm/IR/IntrinsicsRISCVXAccel.td`, included from
`IntrinsicsRISCV.td`) and a selection pattern mapping each intrinsic to its instruction. The MLIR lowering then emits
`llvm.call_intrinsic` instead of inline assembly.

There's a larger design choice here:

| | Matrix registers as immediates (this design) | Matrix registers as an LLVM register class |
|---|---|---|
| Who allocates `m0`–`m7` | Your MLIR pass (part 14, step 12) | LLVM's register allocator |
| LLVM changes | Instructions, intrinsics | Also a register class, spill/reload code, calling-convention rules |
| Precedent | Gemmini (addresses in a scratchpad) | Intel AMX: tile registers `tmm0`–`tmm7` are an LLVM register class |
| Fits | Few registers, explicitly scheduled, asynchronous | Synchronous use mixed with normal code |

For an asynchronous unit with 8 registers and explicit double-buffering, allocating in MLIR is simpler and keeps the
buffering decisions in one place.

## Step 6: Rebuild LLVM

**Where:** Mac · **In:** patched LLVM source · **Out:** rebuilt `llc`, `llvm-mc`, `llvm-objdump`

Rebuild with the configuration from [02-setup.md](02-setup.md). Then check that the assembler accepts the new syntax:

```sh
echo 'accel.mma u1, m0, m4, m5' | build/bin/llvm-mc -triple=riscv64 -mattr=+xaccel -show-encoding
```

## Step 7: Write coprocessor instructions as inline assembly

**Where:** Mac · **In:** [insn.mlir](accel/insn.mlir) · **Out:** `insn.ll`

This route needs no LLVM changes. RISC-V assemblers accept `.insn r opcode, funct3, funct7, rd, rs1, rs2` for any
R-type instruction. Fields that hold coprocessor values (unit and register numbers) are written as `x<n>`, which
encodes the number `n`. `insn.mlir`:

```mlir
// accel.ld u1 m4, (a), stride ; accel.mma u1 m0 += m4*m5 ; accel.st u1 m0, (c), stride ; accel.wait u1
llvm.func @tile_ops(%a: !llvm.ptr, %c: !llvm.ptr, %stride: i64) {
  llvm.inline_asm has_side_effects ".insn r 0x0b, 0, 0, x12, $0, $1", "r,r,~{memory}" %a, %stride : (!llvm.ptr, i64) -> ()
  llvm.inline_asm has_side_effects ".insn r 0x0b, 3, 0, x8, x4, x5", "" : () -> ()
  llvm.inline_asm has_side_effects ".insn r 0x0b, 1, 0, x8, $0, $1", "r,r,~{memory}" %c, %stride : (!llvm.ptr, i64) -> ()
  llvm.inline_asm has_side_effects ".insn r 0x0b, 7, 0, x8, x0, x0", "~{memory}" : () -> ()
  llvm.return
}
```

- `x12` in the `rd` position is 0b01100: unit 1, register m4. `x8` is unit 1, register m0.
- `$0`, `$1` are the operands; the constraint string `"r,r"` asks for them in general-purpose registers.
- `~{memory}` tells LLVM the instruction reads or writes memory, so it doesn't move loads and stores across it.
- `has_side_effects` keeps instructions with no outputs from being deleted.

```sh
$M/mlir-translate --mlir-to-llvmir insn.mlir -o insn.ll
```

## Step 8: Compile for RISC-V

**Where:** Mac · **In:** `insn.ll` · **Out:** `insn.o`

```sh
$M/llc -O2 -mtriple=riscv64-unknown-linux-gnu -mattr=+m,+a,+f,+d,+c -target-abi=lp64d -filetype=obj insn.ll -o insn.o
```

## Step 9: Check the encodings

**Where:** Mac · **In:** `insn.o` · **Out:** disassembly

```sh
$M/llvm-objdump -d insn.o
```

```
0000000000000000 <tile_ops>:
       0: 00c5060b     	<unknown>
       4: 0052340b     	<unknown>
       8: 00c5940b     	<unknown>
       c: 0000740b     	<unknown>
      10: 8082         	ret
```

Decoding `00c5060b`: opcode `0x0b` (custom-0), `rd` = 12 (unit 1, m4), `funct3` = 0 (`ld`), `rs1` = 10 (`a0`, the
base address), `rs2` = 12 (`a2`, the stride). Standard LLVM shows the instructions as `<unknown>`; after steps 2–6,
`llvm-objdump --mattr=+xaccel` prints them by name.

## Step 10: Build the C reference model

**Where:** Mac · **In:** [accel_ref.c](accel/accel_ref.c), [test_ref.c](accel/test_ref.c) · **Out:** `test_ref`

`accel_ref.c` implements each instruction as a C function over an array of matrix registers, for example:

```c
void accel_mma(int64_t unit, int64_t md, int64_t ma, int64_t mb) {
  for (int i = 0; i < T; i++)
    for (int k = 0; k < T; k++)
      for (int j = 0; j < T; j++)
        mreg[unit][md][i][j] += mreg[unit][ma][i][k] * mreg[unit][mb][k][j];
}
```

It executes each instruction immediately, so `accel_wait` does nothing and timing isn't modelled. Part 14's last
steps can lower `accel` operations to calls to these functions instead of `.insn`, which tests the whole compiler on
this Mac. `test_ref.c` issues a 128×128×256 matmul across 4 units by hand, with A and B tiles alternating between two
register pairs, as the compiler will:

```sh
clang -O2 accel_ref.c test_ref.c -o test_ref
```

## Step 11: Run the reference test

**Where:** Mac · **In:** `test_ref` · **Out:** printed maximum error

```sh
./test_ref        # → max error 0
```

The inputs are small integers, so every product and sum is exact in `f32`.

The next stage of a real project is an instruction-set simulator: extend Spike (the RISC-V reference simulator) with
the `custom-0` instructions, reusing `accel_ref.c` for their behaviour and adding queue and engine timing from the
model. That lets the `.insn` binaries from part 14 run.
