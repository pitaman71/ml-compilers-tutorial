// What convert-accel-to-llvm{mode=call} produces for one unit computing C += A * B (128x128x128),
// before the standard lowering. Each accel operation became: address and stride arithmetic on the
// tile's memref view, then a call into the reference model (accel_ref.c).
func.func private @accel_ld(i64, i64, i64, i64)
func.func private @accel_st(i64, i64, i64, i64)
func.func private @accel_mma(i64, i64, i64, i64)
func.func private @accel_wait(i64)

// Byte address and byte row stride of a 64x64 tile view.
func.func @tile_addr(%v: memref<64x64xf32, strided<[?, 1], offset: ?>>) -> (i64, i64) {
  %c4 = arith.constant 4 : index
  %base, %off, %sz:2, %st:2 = memref.extract_strided_metadata %v
      : memref<64x64xf32, strided<[?, 1], offset: ?>> -> memref<f32>, index, index, index, index, index
  %p = memref.extract_aligned_pointer_as_index %v : memref<64x64xf32, strided<[?, 1], offset: ?>> -> index
  %offb = arith.muli %off, %c4 : index
  %addr = arith.addi %p, %offb : index
  %strideb = arith.muli %st#0, %c4 : index
  %a = arith.index_cast %addr : index to i64
  %s = arith.index_cast %strideb : index to i64
  return %a, %s : i64, i64
}

func.func @mm(%A: memref<128x128xf32>, %B: memref<128x128xf32>, %C: memref<128x128xf32>) attributes {llvm.emit_c_interface} {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %u = arith.constant 0 : i64
  %m0 = arith.constant 0 : i64
  %m2 = arith.constant 2 : i64
  %m4 = arith.constant 4 : i64
  scf.for %i = %c0 to %c128 step %c64 {
    scf.for %j = %c0 to %c128 step %c64 {
      %cv = memref.subview %C[%i, %j] [64, 64] [1, 1] : memref<128x128xf32> to memref<64x64xf32, strided<[128, 1], offset: ?>>
      %cvd = memref.cast %cv : memref<64x64xf32, strided<[128, 1], offset: ?>> to memref<64x64xf32, strided<[?, 1], offset: ?>>
      %ca, %cs = func.call @tile_addr(%cvd) : (memref<64x64xf32, strided<[?, 1], offset: ?>>) -> (i64, i64)
      func.call @accel_ld(%u, %m0, %ca, %cs) : (i64, i64, i64, i64) -> ()          // accumulator = C tile
      scf.for %k = %c0 to %c128 step %c64 {
        %av = memref.subview %A[%i, %k] [64, 64] [1, 1] : memref<128x128xf32> to memref<64x64xf32, strided<[128, 1], offset: ?>>
        %bv = memref.subview %B[%k, %j] [64, 64] [1, 1] : memref<128x128xf32> to memref<64x64xf32, strided<[128, 1], offset: ?>>
        %avd = memref.cast %av : memref<64x64xf32, strided<[128, 1], offset: ?>> to memref<64x64xf32, strided<[?, 1], offset: ?>>
        %bvd = memref.cast %bv : memref<64x64xf32, strided<[128, 1], offset: ?>> to memref<64x64xf32, strided<[?, 1], offset: ?>>
        %aa, %as = func.call @tile_addr(%avd) : (memref<64x64xf32, strided<[?, 1], offset: ?>>) -> (i64, i64)
        %ba, %bs = func.call @tile_addr(%bvd) : (memref<64x64xf32, strided<[?, 1], offset: ?>>) -> (i64, i64)
        func.call @accel_ld(%u, %m2, %aa, %as) : (i64, i64, i64, i64) -> ()
        func.call @accel_ld(%u, %m4, %ba, %bs) : (i64, i64, i64, i64) -> ()
        func.call @accel_mma(%u, %m0, %m2, %m4) : (i64, i64, i64, i64) -> ()
      }
      func.call @accel_st(%u, %m0, %ca, %cs) : (i64, i64, i64, i64) -> ()
    }
  }
  func.call @accel_wait(%u) : (i64) -> ()
  return
}
