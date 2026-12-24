// RUN: not triton-opt %s --pipeline-dag-analysis='json-output=%t.json' -o /dev/null 2>&1 | FileCheck %s

// CHECK: pipeline DAG:
// CHECK: linalg.fill
func.func @unsupported(%init: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %zero = arith.constant 0.0 : f32
  %filled = linalg.fill ins(%zero : f32) outs(%init : tensor<16x16xf32>)
      -> tensor<16x16xf32>
  return %filled : tensor<16x16xf32>
}
