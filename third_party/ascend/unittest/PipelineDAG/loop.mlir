// RUN: triton-opt %s --pipeline-dag-analysis='json-output=%t.json' -o /dev/null
// RUN: cat %t.json | FileCheck %s

// CHECK: "kind": "structural"
// CHECK: "op": "scf.for"
// CHECK: "pipeMask": [
// CHECK: "cube"
// CHECK: "vector"
// CHECK: "kind": "pipe_proxy"
// CHECK: "kind": "pipe_proxy"
// CHECK: "kind": "for-body"
// CHECK: "kind": "instruction"
// CHECK: "op": "math.exp"
// CHECK: "pipe": "vector"
// CHECK: "kind": "instruction"
// CHECK: "op": "linalg.matmul"
// CHECK: "pipe": "cube"
// CHECK: "carriedEdges": [
// CHECK: "kind": "ssa"
// CHECK: "distance": 1
func.func @loop(%a: tensor<16x16xf16>,
                %b: tensor<16x16xf16>,
                %init: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %empty = tensor.empty() : tensor<16x16xf32>
  %res = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %empty) -> (tensor<16x16xf32>) {
    %e = math.exp %acc : tensor<16x16xf32>
    %mm = linalg.matmul ins(%a, %b : tensor<16x16xf16>, tensor<16x16xf16>)
        outs(%e : tensor<16x16xf32>) -> tensor<16x16xf32>
    scf.yield %mm : tensor<16x16xf32>
  }
  return %res : tensor<16x16xf32>
}
