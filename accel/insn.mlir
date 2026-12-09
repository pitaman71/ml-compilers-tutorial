// accel.ld u1 m4, (a), stride ; accel.mma u1 m0 += m4*m5 ; accel.st u1 m0, (c), stride ; accel.wait u1
llvm.func @tile_ops(%a: !llvm.ptr, %c: !llvm.ptr, %stride: i64) {
  llvm.inline_asm has_side_effects ".insn r 0x0b, 0, 0, x12, $0, $1", "r,r,~{memory}" %a, %stride : (!llvm.ptr, i64) -> ()
  llvm.inline_asm has_side_effects ".insn r 0x0b, 3, 0, x8, x4, x5", "" : () -> ()
  llvm.inline_asm has_side_effects ".insn r 0x0b, 1, 0, x8, $0, $1", "r,r,~{memory}" %c, %stride : (!llvm.ptr, i64) -> ()
  llvm.inline_asm has_side_effects ".insn r 0x0b, 7, 0, x8, x0, x0", "~{memory}" : () -> ()
  llvm.return
}
