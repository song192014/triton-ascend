// RUN: not triton-opt %s --pipeline-dag-analysis='json-output=-' -o /dev/null 2>&1 | FileCheck %s

// CHECK: pipeline DAG: JSON output to stdout
// CHECK: not supported
func.func @empty() {
  return
}
