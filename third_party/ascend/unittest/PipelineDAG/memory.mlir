// RUN: triton-opt %s --pipeline-dag-analysis='json-output=%t.json' -o /dev/null
// RUN: cat %t.json | FileCheck %s

// CHECK: "edges": [
// CHECK: "src": 0
// CHECK: "dst": 1
// CHECK: "kind": "memory_raw"
// CHECK: "strength": "must"
func.func @memory(%gm: memref<16x16xf16>,
                  %b: tensor<16x16xf16>,
                  %init: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %local = memref.alloc() : memref<16x16xf16>
  memref.copy %gm, %local : memref<16x16xf16> to memref<16x16xf16>
  %q = bufferization.to_tensor %local restrict writable : memref<16x16xf16> to tensor<16x16xf16>
  %mm = linalg.matmul ins(%q, %b : tensor<16x16xf16>, tensor<16x16xf16>)
      outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %mm : tensor<16x16xf32>
}
