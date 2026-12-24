// RUN: triton-opt %s --pipeline-dag-analysis='json-output=%t.json' -o /dev/null
// RUN: cat %t.json | FileCheck %s

// CHECK: "kind": "instruction"
// CHECK: "op": "linalg.matmul"
// CHECK: "pipe": "cube"
// CHECK: "kind": "instruction"
// CHECK: "op": "math.exp"
// CHECK: "pipe": "vector"
// CHECK: "src": 0
// CHECK: "dst": 1
// CHECK: "kind": "ssa"
func.func @ssa(%a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %init: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %mm = linalg.matmul ins(%a, %b : tensor<16x16xf16>, tensor<16x16xf16>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  %out = math.exp %mm : tensor<16x16xf32>
  return %out : tensor<16x16xf32>
}
