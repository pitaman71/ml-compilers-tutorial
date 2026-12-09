# 4. Other CPU targets

Compiles the target-independent `mlp.ll` from [03-cpu-flow-mlp.md](03-cpu-flow-mlp.md) for three more CPUs. Code is
always generated on the Mac with `llc`; only linking and running happen elsewhere.

| Step | Where | In | Out | Status |
|---|---|---|---|---|
| A1 | Mac | `mlp.ll` | `mlp-a64-linux.o` (ELF AArch64 object) | Verified |
| A2 | Docker arm64 | `mlp-a64-linux.o`, `mlp_driver.c` | `mlp-a64-linux` (AArch64 Linux executable) | Not yet run |
| A3 | Docker arm64 | `mlp-a64-linux` | printed output row | Not yet run |
| M1 | Mac | `mlp.ll` | `mlp-a64-mac.o` (Mach-O arm64 object) | Verified |
| M2 | Mac | `mlp-a64-mac.o`, `mlp_driver.c` | `mlp-a64-mac` (arm64 macOS executable, ad-hoc signed) | Verified |
| M3 | Mac | `mlp-x86-mac`, `mlp-a64-mac` | `mlp-universal` (x86-64 + arm64 in one file) | Verified |
| M4 | Apple Silicon Mac | `mlp-a64-mac` or `mlp-universal` | printed output row | Not yet run |
| R1 | Mac | `mlp.ll` | `mlp-rv-linux.o` (ELF RISC-V object, RV64GC, double-float ABI) | Verified |
| R2 | Docker x86 | `mlp-rv-linux.o`, `mlp_driver.c` | `mlp-rv-linux` (RISC-V Linux executable) | Not yet run |
| R3 | Docker x86 | `mlp-rv-linux` | printed output row | Not yet run |

Each run should print the same row as the x86 Mac run in part 3. Mac commands start with:

```sh
cd /Users/pitaman/sand/llvm/llama-mlir
M=/usr/local/opt/llvm@22/bin
P=mlp
```

Docker commands run in `/Users/pitaman/sand/llvm/llama-mlir` inside the container, with `P=mlp` set.

## AArch64 Linux, in Docker

### Step A1: Compile for AArch64 Linux

**Where:** Mac · **In:** `mlp.ll` · **Out:** `mlp-a64-linux.o`

```sh
$M/llc -O2 -mtriple=aarch64-unknown-linux-gnu -filetype=obj $P.ll -o $P-a64-linux.o
```

This targets the base ARMv8-A instruction set, including NEON. Add e.g. `-mattr=+sve` for newer extensions; QEMU
emulates them.

### Step A2: Link in the arm64 container

**Where:** Docker arm64 (`docker start -ai mlir-arm64`) · **In:** `mlp-a64-linux.o`, `mlp_driver.c` ·
**Out:** `mlp-a64-linux`

```sh
gcc -O2 mlp_driver.c $P-a64-linux.o -o $P-a64-linux
```

The `mlir-arm64` container is a complete AArch64 Ubuntu system emulated by QEMU, so its native `gcc` links the
program.

### Step A3: Run

**Where:** Docker arm64 · **In:** `mlp-a64-linux` · **Out:** printed output row

```sh
./$P-a64-linux
```

Alternatives:

- **Cross-link in the x86 container**, as for RISC-V: `apt install gcc-aarch64-linux-gnu`, link with
  `aarch64-linux-gnu-gcc -static`, run with `qemu-aarch64`.
- **Real ARM hardware:** an AWS Graviton instance (e.g. `c7g.large`) runs the same `mlp-a64-linux` natively.

## arm64 macOS

**This Intel Mac can't run arm64 code.** Rosetta translates x86-64 programs to run on Apple Silicon, not the other
way round, and there's no arm64 emulator for macOS programs on Intel Macs. Steps M1–M3 run here; step M4 needs an
Apple Silicon Mac.

### Step M1: Compile for arm64 macOS

**Where:** Mac · **In:** `mlp.ll` · **Out:** `mlp-a64-mac.o`

```sh
$M/llc -O2 -mtriple=arm64-apple-macosx14.0 -filetype=obj $P.ll -o $P-a64-mac.o
```

### Step M2: Link

**Where:** Mac · **In:** `mlp-a64-mac.o`, `mlp_driver.c` · **Out:** `mlp-a64-mac`

```sh
clang -arch arm64 -O2 mlp_driver.c $P-a64-mac.o -o $P-a64-mac
file $P-a64-mac                                  # → Mach-O 64-bit executable arm64
codesign -dv $P-a64-mac 2>&1 | grep Signature    # → Signature=adhoc
```

Xcode's clang links against the arm64 part of the macOS SDK. Apple Silicon refuses to run unsigned arm64 code; the
linker signs arm64 executables automatically (ad-hoc), which is enough to run them.

### Step M3 (optional): Make a universal binary

**Where:** Mac · **In:** `mlp-x86-mac` (part 3), `mlp-a64-mac` · **Out:** `mlp-universal`

```sh
lipo -create $P-x86-mac $P-a64-mac -output $P-universal
lipo -info $P-universal                # → x86_64 arm64
./$P-universal                         # runs the x86-64 part on this Mac
```

### Step M4: Run on Apple Silicon

**Where:** Apple Silicon Mac · **In:** `mlp-a64-mac` or `mlp-universal` · **Out:** printed output row

```sh
xattr -d com.apple.quarantine mlp-a64-mac   # only if it was copied through a browser, AirDrop or a download
./mlp-a64-mac
```

Without an Apple Silicon Mac, rent an EC2 Mac instance (e.g. `mac2.metal`, Apple M1). These run on dedicated hosts
with a 24-hour minimum charge.

## RISC-V 64 Linux, in Docker

### Step R1: Compile for RISC-V

**Where:** Mac · **In:** `mlp.ll` · **Out:** `mlp-rv-linux.o`

```sh
$M/llc -O2 -mtriple=riscv64-unknown-linux-gnu -mattr=+m,+a,+f,+d,+c -target-abi=lp64d \
  -filetype=obj $P.ll -o $P-rv-linux.o
```

- `-mattr=+m,+a,+f,+d,+c` is the standard RV64GC base (G = IMAFD).
- `-target-abi=lp64d` selects the hard-float ABI that the GNU toolchain uses. Without it, `llc` uses the soft-float
  ABI and linking fails with a soft-float/double-float mismatch.

### Step R2: Link in the x86 container

**Where:** Docker x86 (`docker start -ai mlir`) · **In:** `mlp-rv-linux.o`, `mlp_driver.c` · **Out:** `mlp-rv-linux`

```sh
riscv64-linux-gnu-gcc -O2 -static mlp_driver.c $P-rv-linux.o -o $P-rv-linux
```

`-static` avoids needing a RISC-V copy of the C library at run time.

### Step R3: Run under QEMU

**Where:** Docker x86 · **In:** `mlp-rv-linux` · **Out:** printed output row

```sh
qemu-riscv64 ./$P-rv-linux
```

Spike, the RISC-V reference simulator, is easier to extend with custom instructions (parts 11–14). It needs a proxy
kernel (`pk`) to run Linux programs.

## Things to try

- Compare the generated assembly: replace `-filetype=obj ... -o X.o` with `-filetype=asm -o X.s` and read the matmul
  loop for each target.
- Add `+v` (RISC-V) or `+sve` (AArch64). On its own this changes little, because the loops are scalar and `llc` does
  no loop vectorization. Running `$M/opt -O2` on `mlp.ll` before `llc` lets LLVM vectorize. Vectorizing in MLIR
  instead is covered in part 10.
