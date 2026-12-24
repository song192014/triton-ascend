// RUN: triton-opt %s --pipeline-dag-analysis='print-dag=true' -o /dev/null 2>&1 | FileCheck %s

// CHECK: [pipeline-dag] module=
// CHECK: [pipeline-dag] function @print_dag
// CHECK: [pipeline-dag]   region #0 kind=function
// CHECK: [pipeline-dag]   node #0 kind=instruction op=memref.copy pipe=mte2
// CHECK: [pipeline-dag]   node #1 kind=instruction op=linalg.matmul pipe=cube
// CHECK: [pipeline-dag]   edge #0 -> #1 kind=memory_raw strength=must
// CHECK: [pipeline-dag]   glue #0 op=memref.alloc seq=0 pinned
// CHECK: [pipeline-dag]   glue #1 op=bufferization.to_tensor{{.*}} owner=#1
func.func @print_dag(%gm: memref<16x16xf16>,
                     %b: tensor<16x16xf16>,
                     %init: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %local = memref.alloc() : memref<16x16xf16>
  memref.copy %gm, %local : memref<16x16xf16> to memref<16x16xf16>
  %q = bufferization.to_tensor %local restrict writable : memref<16x16xf16> to tensor<16x16xf16>
  %mm = linalg.matmul ins(%q, %b : tensor<16x16xf16>, tensor<16x16xf16>)
      outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %mm : tensor<16x16xf32>
}
