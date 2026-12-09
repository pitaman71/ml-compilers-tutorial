module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %mm = transform.structured.match ops{["linalg.matmul"]} attributes {accel.offload} in %root
        : (!transform.any_op) -> !transform.any_op
    // One forall iteration per 64x64 output block; blocks are dealt to units round-robin later
    %blk, %forall = transform.structured.tile_using_forall %mm tile_sizes [64, 64]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %tile, %lk = transform.structured.tile_using_for %blk tile_sizes [0, 0, 64]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    // Pad partial tiles (8 rows, 32-column/32-deep edges) up to full 64x64x64 with zeros
    %padded, %pad, %copy = transform.structured.pad %tile pad_to_multiple_of [64, 64, 64]
        {padding_values = [0.0 : f32, 0.0 : f32, 0.0 : f32], padding_dimensions = [0, 1, 2]}
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}
