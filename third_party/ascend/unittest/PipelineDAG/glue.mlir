// RUN: triton-opt %s --pipeline-dag-analysis='dot-output=-' -o /dev/null | FileCheck %s

// CHECK: label="function: glue"
// CHECK-NOT: bufferization.to_tensor
// CHECK-NOT: memref.alloc
// CHECK: label="#0 memref.copy\npipe=mte2
// CHECK: label="#1 linalg.matmul\npipe=cube
// CHECK: label="RAW" color="red" style="solid"
// CHECK-NOT: bufferization.to_tensor
// CHECK-NOT: memref.alloc
func.func @glue(%gm: memref<16x16xf16>,
                %b: tensor<16x16xf16>,
                %init: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %local = memref.alloc() : memref<16x16xf16>
  memref.copy %gm, %local : memref<16x16xf16> to memref<16x16xf16>
  %q = bufferization.to_tensor %local restrict writable : memref<16x16xf16> to tensor<16x16xf16>
  %mm = linalg.matmul ins(%q, %b : tensor<16x16xf16>, tensor<16x16xf16>)
      outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %mm : tensor<16x16xf32>
}
