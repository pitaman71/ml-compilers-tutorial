func.func @qkv(%x: tensor<8x288xf32>, %w: tensor<288x288xf32>, %o: tensor<8x288xf32>) -> tensor<8x288xf32> {
  %r = linalg.matmul {accel.offload} ins(%x, %w : tensor<8x288xf32>, tensor<288x288xf32>)
                     outs(%o : tensor<8x288xf32>) -> tensor<8x288xf32>
  return %r : tensor<8x288xf32>
}
