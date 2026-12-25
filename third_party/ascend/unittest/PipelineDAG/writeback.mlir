// RUN: triton-opt %s --pipeline-dag-writeback -o - | FileCheck %s
// RUN: triton-opt %s --pipeline-dag-writeback \
// RUN:   --pipeline-dag-analysis='print-dag=true' -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DAG

// An untransformed DAG must round-trip without changing the IR, and the
// rebuilt DAG must report the same node sequence.

// DAG-LABEL: [pipeline-dag] function @writeback_identity
// DAG:         node #0 kind=instruction op=memref.copy pipe=mte2 seq=1
// DAG:         node #1 kind=instruction op=linalg.matmul pipe=cube seq=3

// CHECK-LABEL: func.func @writeback_identity
// CHECK:         memref.copy
// CHECK-NEXT:    bufferization.to_tensor
// CHECK-NEXT:    linalg.matmul
func.func @writeback_identity(%gm: memref<16x16xf16>,
                              %b: tensor<16x16xf16>,
                              %init: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %local = memref.alloc() : memref<16x16xf16>
  memref.copy %gm, %local : memref<16x16xf16> to memref<16x16xf16>
  %q = bufferization.to_tensor %local restrict writable : memref<16x16xf16> to tensor<16x16xf16>
  %mm = linalg.matmul ins(%q, %b : tensor<16x16xf16>, tensor<16x16xf16>)
      outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %mm : tensor<16x16xf32>
}

// Nested regions are reordered independently; the terminator stays last.

// CHECK-LABEL: func.func @writeback_nested
// CHECK:         scf.for
// CHECK:           memref.copy
// CHECK-NEXT:      bufferization.to_tensor
// CHECK-NEXT:      linalg.matmul
// CHECK-NEXT:      scf.yield
func.func @writeback_nested(%n: index, %gm: memref<16x16xf16>,
                            %b: tensor<16x16xf16>,
                            %init: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (tensor<16x16xf32>) {
    %local = memref.alloc() : memref<16x16xf16>
    memref.copy %gm, %local : memref<16x16xf16> to memref<16x16xf16>
    %q = bufferization.to_tensor %local restrict writable : memref<16x16xf16> to tensor<16x16xf16>
    %mm = linalg.matmul ins(%q, %b : tensor<16x16xf16>, tensor<16x16xf16>)
        outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>
    scf.yield %mm : tensor<16x16xf32>
  }
  return %res : tensor<16x16xf32>
}
