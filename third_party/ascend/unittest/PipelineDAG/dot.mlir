// RUN: triton-opt %s --pipeline-dag-analysis='dot-output=-' -o /dev/null | FileCheck %s

// CHECK: digraph pipeline_dag
// CHECK: label="function: ssa"
// CHECK: label="region 0: function"
// CHECK: #0 linalg.matmul\npipe=cube
// CHECK: #1 math.exp\npipe=vector
// CHECK: label="SSA" color="black" style="solid"
func.func @ssa(%a: tensor<16x16xf16>,
               %b: tensor<16x16xf16>,
               %init: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %mm = linalg.matmul ins(%a, %b : tensor<16x16xf16>, tensor<16x16xf16>)
      outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  %exp = math.exp %mm : tensor<16x16xf32>
  return %exp : tensor<16x16xf32>
}
