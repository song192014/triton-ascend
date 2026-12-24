// RUN: triton-opt %s --pipeline-dag-analysis='json-output=%t.json' -o /dev/null
// RUN: cat %t.json | FileCheck %s

// CHECK: "schema": "triton-ascend.pipeline-dag"
// CHECK: "version": 1
// CHECK: "functions": [
// CHECK: "name": "empty"
// CHECK: "regions": [
// CHECK: "kind": "function"
// CHECK: "nodes": [
// CHECK: "edges": [
// CHECK: "carriedEdges": [
// CHECK: "glue": [
func.func @empty() {
  return
}
