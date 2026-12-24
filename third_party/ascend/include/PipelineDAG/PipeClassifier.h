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

#ifndef TRITON_ASCEND_PIPELINE_DAG_PIPE_CLASSIFIER_H
#define TRITON_ASCEND_PIPELINE_DAG_PIPE_CLASSIFIER_H

#include <string>

#include "mlir/IR/Operation.h"

#include "ascend/include/PipelineDAG/DAG.h"

namespace mlir {
namespace triton {
namespace pipelinedag {

enum class OpClassKind { Instruction, Glue, Structural, Unsupported };

struct OpClass {
  OpClassKind kind = OpClassKind::Unsupported;
  Pipe pipe = Pipe::Unknown;
  std::string reason;
};

OpClass classifyOp(Operation *op);

/// Glue that must remain pinned (allocations and global-memory roots).
bool isAlwaysPinnedGlue(Operation *op);

/// Known synchronization/barrier operations. M0 treats these as unsupported.
bool isSyncOrBarrier(Operation *op);

} // namespace pipelinedag
} // namespace triton
} // namespace mlir

#endif // TRITON_ASCEND_PIPELINE_DAG_PIPE_CLASSIFIER_H
