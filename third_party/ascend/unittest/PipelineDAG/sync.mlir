// RUN: not triton-opt %s --pipeline-dag-analysis='json-output=%t.json' -o /dev/null 2>&1 | FileCheck %s

// CHECK: pipeline DAG:
// CHECK: synchronization/barrier operation
func.func @sync() {
  gpu.barrier
  return
}
