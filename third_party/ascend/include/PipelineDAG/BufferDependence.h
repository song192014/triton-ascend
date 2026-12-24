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

#ifndef TRITON_ASCEND_PIPELINE_DAG_BUFFER_DEPENDENCE_H
#define TRITON_ASCEND_PIPELINE_DAG_BUFFER_DEPENDENCE_H

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace triton {
namespace pipelinedag {

enum class BufferLocation { Global, Local, Unknown };

struct BufferAccess {
  Value buffer;
  bool read = false;
  bool write = false;
};

using BufferAccessList = llvm::SmallVector<BufferAccess, 4>;

/// Returns the root memref behind a value, following view-like ops,
/// `bufferization.to_tensor`/`to_memref`, and `scf.for` loop-carried arguments.
/// Returns null when the value does not resolve to a memref.
Value traceBufferRoot(Value value);

BufferLocation getBufferLocation(Value bufferRoot);

class BufferDependenceAnalysis {
public:
  explicit BufferDependenceAnalysis(AliasAnalysis &aliasAnalysis);

  /// Collects the logical buffer reads/writes performed by one instruction.
  /// Tensor operands that trace to a buffer through `to_tensor` count as reads.
  LogicalResult collectAccesses(Operation *op, BufferAccessList &out) const;

  /// Conservative aliasing check. Different roots may still be queried through
  /// AliasAnalysis; only a proven NoAlias removes a conflict.
  bool mayAlias(Value lhs, Value rhs) const;

private:
  AliasAnalysis &aliasAnalysis;
};

} // namespace pipelinedag
} // namespace triton
} // namespace mlir

#endif // TRITON_ASCEND_PIPELINE_DAG_BUFFER_DEPENDENCE_H
