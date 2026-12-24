// RUN: triton-opt %s --pipeline-dag-analysis='dot-output=-' -o /dev/null | FileCheck %s

// CHECK: digraph pipeline_dag
// CHECK: label="function: empty"
// CHECK: label="region 0: function"
func.func @empty() {
  return
}
