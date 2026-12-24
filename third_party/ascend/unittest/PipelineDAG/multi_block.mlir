// RUN: not triton-opt %s --pipeline-dag-analysis='json-output=%t.json' -o /dev/null 2>&1 | FileCheck %s

// CHECK: pipeline DAG:
// CHECK: multi-block function regions are not supported
func.func @multi_block(%flag: i1) {
  cf.cond_br %flag, ^bb1, ^bb2
^bb1:
  return
^bb2:
  return
}
