module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %mm = transform.structured.match ops{["linalg.matmul"]} attributes {accel.offload} in %root
        : (!transform.any_op) -> !transform.any_op
    %per_unit, %units = transform.structured.tile_using_forall %mm num_threads [2, 2]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %tile, %li, %lj, %lk = transform.structured.tile_using_for %per_unit tile_sizes [64, 64, 64]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}
