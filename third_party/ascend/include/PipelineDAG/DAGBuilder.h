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

#ifndef TRITON_ASCEND_PIPELINE_DAG_BUILDER_H
#define TRITON_ASCEND_PIPELINE_DAG_BUILDER_H

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

#include "ascend/include/PipelineDAG/DAG.h"

namespace mlir {
namespace triton {
namespace pipelinedag {

class DAGBuilder {
public:
  DAGBuilder(ModuleOp module, AliasAnalysis &aliasAnalysis);

  FailureOr<PipelineDAG> build();

private:
  LogicalResult buildFunction(FunctionDAG &function, func::FuncOp func);
  LogicalResult buildBlock(Block &block, FunctionDAG &function,
                           uint32_t regionId);

  ModuleOp module;
  AliasAnalysis &aliasAnalysis;
};

} // namespace pipelinedag
} // namespace triton
} // namespace mlir

#endif // TRITON_ASCEND_PIPELINE_DAG_BUILDER_H
