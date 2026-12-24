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

#include "ascend/include/PipelineDAG/PipelineDAGPass.h"

#include <llvm/Support/raw_ostream.h>

#include "ascend/include/PipelineDAG/DAGBuilder.h"
#include "ascend/include/PipelineDAG/DAGPrinter.h"

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"

namespace mlir {
namespace triton {

namespace {

class PipelineDAGAnalysisPass
    : public PassWrapper<PipelineDAGAnalysisPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PipelineDAGAnalysisPass)

  PipelineDAGAnalysisPass() = default;

  explicit PipelineDAGAnalysisPass(const PipelineDAGAnalysisOptions &options) {
    dotOutput = options.dotOutput;
    dotIncludeCarried = options.dotIncludeCarried;
    printDag = options.printDag;
  }

  PipelineDAGAnalysisPass(const PipelineDAGAnalysisPass &other)
      : PassWrapper(other) {
    dotOutput = other.dotOutput;
    dotIncludeCarried = other.dotIncludeCarried;
    printDag = other.printDag;
  }

  StringRef getArgument() const final { return "pipeline-dag-analysis"; }
  StringRef getDescription() const final {
    return "Build a pipeline DAG from the pre-CV IR and optionally dump it";
  }

  Option<std::string> dotOutput{
      *this, "dot-output",
      llvm::cl::desc("Write the pipeline DAG as Graphviz DOT to this path "
                     "('-' = stdout)"),
      llvm::cl::init("")};
  Option<bool> dotIncludeCarried{
      *this, "dot-include-carried",
      llvm::cl::desc("Include carried edges in DOT/text output"),
      llvm::cl::init(false)};
  Option<bool> printDag{
      *this, "print-dag",
      llvm::cl::desc("Print a textual node/edge listing to stderr"),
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

    if (printDag)
      pipelinedag::printText(*dag, llvm::errs(), dotIncludeCarried);

    if (!dotOutput.empty()) {
      if (!writeDot(*dag, dotOutput)) {
        module.emitError() << "failed to write pipeline DAG DOT to "
                           << dotOutput;
        signalPassFailure();
        return;
      }
    }
  }

private:
  bool writeDot(const pipelinedag::PipelineDAG &dag, const std::string &path) {
    if (path == "-")
      return succeeded(
          pipelinedag::printDot(dag, llvm::outs(), dotIncludeCarried));

    std::error_code ec;
    llvm::raw_fd_ostream os(path, ec, llvm::sys::fs::OF_Text);
    if (ec)
      return false;
    return succeeded(pipelinedag::printDot(dag, os, dotIncludeCarried));
  }
};

PassRegistration<PipelineDAGAnalysisPass> pipelineDAGAnalysisRegistration;

} // namespace

std::unique_ptr<Pass>
createPipelineDAGAnalysisPass(const PipelineDAGAnalysisOptions &options) {
  return std::make_unique<PipelineDAGAnalysisPass>(options);
}

} // namespace triton
} // namespace mlir
