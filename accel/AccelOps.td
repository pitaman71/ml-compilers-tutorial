// The accel dialect: a matrix coprocessor driven by custom RISC-V instructions.
#ifndef ACCEL_OPS
#define ACCEL_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Accel_Dialect : Dialect {
  let name = "accel";
  let cppNamespace = "::accel";
  let summary = "Asynchronous matrix coprocessor with 64x64 tile registers";
  let useDefaultTypePrinterParser = 1;
}

class Accel_Type<string name, string typeMnemonic> : TypeDef<Accel_Dialect, name> {
  let mnemonic = typeMnemonic;
}

// A value held in one coprocessor matrix register (before register assignment).
def Accel_TileType : Accel_Type<"Tile", "tile"> {
  let parameters = (ins "int64_t":$rows, "int64_t":$cols, "mlir::Type":$elementType);
  let assemblyFormat = "`<` $rows `,` $cols `,` $elementType `>`";
}

class Accel_Op<string mnemonic, list<Trait> traits = []> : Op<Accel_Dialect, mnemonic, traits>;

// Main memory -> matrix register. Asynchronous: returns once queued on the unit.
def Accel_TileLoadOp : Accel_Op<"tile_load"> {
  let arguments = (ins I64Attr:$unit,
                       Arg<MemRefRankOf<[F32], [2]>, "source tile", [MemRead]>:$src);
  let results = (outs Accel_TileType:$result);
  let assemblyFormat = "`unit` `(` $unit `)` $src attr-dict `:` type($src) `->` type($result)";
}

// Matrix register -> main memory. Asynchronous: memory is updated by the next accel.wait.
def Accel_TileStoreOp : Accel_Op<"tile_store"> {
  let arguments = (ins I64Attr:$unit, Accel_TileType:$tile,
                       Arg<MemRefRankOf<[F32], [2]>, "destination tile", [MemWrite]>:$dst);
  let assemblyFormat = "`unit` `(` $unit `)` $tile `,` $dst attr-dict `:` type($tile) `,` type($dst)";
}

// Register-to-register operations.
def Accel_TileZeroOp : Accel_Op<"tile_zero", [Pure]> {
  let arguments = (ins I64Attr:$unit);
  let results = (outs Accel_TileType:$result);
  let assemblyFormat = "`unit` `(` $unit `)` attr-dict `:` type($result)";
}

def Accel_TileMmaOp : Accel_Op<"tile_mma", [Pure, AllTypesMatch<["acc", "a", "b", "result"]>]> {
  let summary = "acc + a * b on 64x64 tiles";
  let arguments = (ins I64Attr:$unit, Accel_TileType:$acc, Accel_TileType:$a, Accel_TileType:$b);
  let results = (outs Accel_TileType:$result);
  let assemblyFormat = "`unit` `(` $unit `)` $acc `,` $a `,` $b attr-dict `:` type($result)";
}

def Accel_TileMoveOp : Accel_Op<"tile_move", [Pure, AllTypesMatch<["src", "result"]>]> {
  let arguments = (ins I64Attr:$unit, Accel_TileType:$src);
  let results = (outs Accel_TileType:$result);
  let assemblyFormat = "`unit` `(` $unit `)` $src attr-dict `:` type($result)";
}

// Block until every operation queued on the unit has completed.
def Accel_WaitOp : Accel_Op<"wait", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins I64Attr:$unit);
  let assemblyFormat = "`unit` `(` $unit `)` attr-dict";
}

#endif // ACCEL_OPS
