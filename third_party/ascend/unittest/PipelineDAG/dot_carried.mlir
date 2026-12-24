// RUN: triton-opt %s --pipeline-dag-analysis='dot-output=-' -o /dev/null | FileCheck %s --check-prefix=NO --implicit-check-not='d=1'
// RUN: triton-opt %s --pipeline-dag-analysis='dot-output=- dot-include-carried=true' -o /dev/null | FileCheck %s --check-prefix=YES

// NO: label="function: loop"
// YES: label="function: loop"
// YES: label="SSA d=1"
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
