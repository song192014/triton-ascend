// RUN: triton-opt %s --pipeline-dag-analysis='json-output=%t.json' -o /dev/null
// RUN: cat %t.json | FileCheck %s

// CHECK: "op": "memref.copy"
// CHECK: "pipe": "mte2"
// CHECK: "op": "linalg.matmul"
// CHECK: "pipe": "cube"
// CHECK: "op": "memref.alloc"
// CHECK: "owner": null
// CHECK: "op": "bufferization.to_tensor"
// CHECK: "owner": 1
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
