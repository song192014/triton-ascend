/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#include "ascend/include/PipelineDAG/PipelineDAGWritebackPass.h"

#include <llvm/Support/raw_ostream.h>

#include "ascend/include/PipelineDAG/DAGBuilder.h"
#include "ascend/include/PipelineDAG/DAGPrinter.h"
#include "ascend/include/PipelineDAG/DAGWriteback.h"

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir {
namespace triton {

namespace {

class PipelineDAGWritebackPass
    : public PassWrapper<PipelineDAGWritebackPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PipelineDAGWritebackPass)

  PipelineDAGWritebackPass() = default;

  explicit PipelineDAGWritebackPass(
      const PipelineDAGWritebackOptions &options) {
    verifyAfter = options.verifyAfter;
    printDag = options.printDag;
  }

  PipelineDAGWritebackPass(const PipelineDAGWritebackPass &other)
      : PassWrapper(other) {
    verifyAfter = other.verifyAfter;
    printDag = other.printDag;
  }

  StringRef getArgument() const final { return "pipeline-dag-writeback"; }
  StringRef getDescription() const final {
    return "Write the order recorded in the pipeline DAG back to the IR";
  }

  Option<bool> verifyAfter{
      *this, "verify-after",
      llvm::cl::desc("Verify the module after reordering"),
      llvm::cl::init(true)};
  Option<bool> printDag{
      *this, "print-dag",
      llvm::cl::desc("Print the textual DAG after a successful writeback"),
      llvm::cl::init(false)};

  void runOnOperation() override {
    ModuleOp module = getOperation();
    AliasAnalysis &aliasAnalysis = getAnalysis<AliasAnalysis>();
    pipelinedag::DAGBuilder builder(module, aliasAnalysis);
    FailureOr<pipelinedag::PipelineDAG> dag = builder.build();
    if (failed(dag)) {
      signalPassFailure();
      return;
    }

    bool changed = false;
    if (failed(pipelinedag::writeBackDAG(*dag, &changed))) {
      signalPassFailure();
      return;
    }

    if (printDag) {
      // Node/glue sequence numbers are refreshed by the writeback, but edge
      // sets (in particular PipeOrder) belong to the pre-reorder graph.  Print
      // a freshly rebuilt DAG so debug output matches the IR.
      FailureOr<pipelinedag::PipelineDAG> rebuilt = builder.build();
      if (failed(rebuilt)) {
        signalPassFailure();
        return;
      }
      pipelinedag::printText(*rebuilt, llvm::errs(), /*includeCarried=*/true);
    }

    // Reordering is an IR transformation: fail fast if the module is no longer
    // valid.
    (void)changed;
    if (verifyAfter && failed(verify(module))) {
      module.emitError() << "pipeline DAG writeback produced invalid IR";
      signalPassFailure();
      return;
    }
  }
};

PassRegistration<PipelineDAGWritebackPass> pipelineDAGWritebackRegistration;

} // namespace

std::unique_ptr<Pass>
createPipelineDAGWritebackPass(const PipelineDAGWritebackOptions &options) {
  return std::make_unique<PipelineDAGWritebackPass>(options);
}

} // namespace triton
} // namespace mlir
