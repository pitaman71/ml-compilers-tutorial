func.func @two(%A: tensor<256x512xf32>, %B: tensor<512x256xf32>, %C: tensor<256x256xf32>,
               %x: tensor<4x8xf32>, %w: tensor<8x16xf32>, %z: tensor<4x16xf32>) -> (tensor<256x256xf32>, tensor<4x16xf32>) {
  %big = linalg.matmul {accel.offload, accel.plan = {units = [2, 2], block = [1, 2], stages = 2}}
           ins(%A, %B : tensor<256x512xf32>, tensor<512x256xf32>) outs(%C : tensor<256x256xf32>) -> tensor<256x256xf32>
  %small = linalg.matmul ins(%x, %w : tensor<4x8xf32>, tensor<8x16xf32>) outs(%z : tensor<4x16xf32>) -> tensor<4x16xf32>
  return %big, %small : tensor<256x256xf32>, tensor<4x16xf32>
}
