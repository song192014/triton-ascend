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

#include "ascend/include/PipelineDAG/BufferDependence.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

using namespace mlir;

namespace mlir {
namespace triton {
namespace pipelinedag {

namespace {

Value peelOne(Value value) {
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    Operation *parent = arg.getOwner()->getParentOp();
    if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
      if (arg.getArgNumber() == 0)
        return {};
      unsigned initIndex = arg.getArgNumber() - 1;
      if (initIndex < forOp.getInitArgs().size())
        return forOp.getInitArgs()[initIndex];
    }
    return {};
  }

  Operation *def = value.getDefiningOp();
  if (!def)
    return {};
  if (auto view = dyn_cast<ViewLikeOpInterface>(def))
    return view.getViewSource();
  if (auto toTensor = dyn_cast<bufferization::ToTensorOp>(def))
    return toTensor.getBuffer();
  if (auto toMemref = dyn_cast<bufferization::ToMemrefOp>(def))
    return toMemref.getTensor();
  return {};
}

void addAccess(BufferAccessList &out, Value value, bool read, bool write) {
  Value root = traceBufferRoot(value);
  if (!root)
    return;
  for (BufferAccess &access : out) {
    if (access.buffer == root) {
      access.read |= read;
      access.write |= write;
      return;
    }
  }
  out.push_back(BufferAccess{root, read, write});
}

} // namespace

Value traceBufferRoot(Value value) {
  if (!value)
    return {};
  while (Value source = peelOne(value))
    value = source;
  if (!isa<BaseMemRefType>(value.getType()))
    return {};
  return value;
}

BufferLocation getBufferLocation(Value bufferRoot) {
  Value root = traceBufferRoot(bufferRoot);
  if (!root)
    return BufferLocation::Unknown;

  if (auto arg = dyn_cast<BlockArgument>(root)) {
    Operation *parent = arg.getOwner()->getParentOp();
    if (isa<func::FuncOp>(parent))
      return BufferLocation::Global;
    return BufferLocation::Unknown;
  }

  Operation *def = root.getDefiningOp();
  if (!def)
    return BufferLocation::Unknown;
  if (isa<memref::AllocOp, memref::AllocaOp>(def))
    return BufferLocation::Local;
  if (isa<memref::GetGlobalOp>(def))
    return BufferLocation::Global;
  return BufferLocation::Unknown;
}

BufferDependenceAnalysis::BufferDependenceAnalysis(
    AliasAnalysis &aliasAnalysis)
    : aliasAnalysis(aliasAnalysis) {}

LogicalResult
BufferDependenceAnalysis::collectAccesses(Operation *op,
                                          BufferAccessList &out) const {
  if (!op)
    return failure();

  if (auto copy = dyn_cast<memref::CopyOp>(op)) {
    addAccess(out, copy.getSource(), true, false);
    addAccess(out, copy.getTarget(), false, true);
  }

  if (auto dps = dyn_cast<DestinationStyleOpInterface>(op)) {
    for (Value input : dps.getDpsInputs()) {
      if (isa<BaseMemRefType>(input.getType()))
        addAccess(out, input, true, false);
    }
    for (Value init : dps.getDpsInits()) {
      if (isa<BaseMemRefType>(init.getType()))
        addAccess(out, init, true, true);
    }
  }

  // Tensor operands that trace to a buffer through `to_tensor`/views are reads
  // by the consuming instruction.
  for (Value operand : op->getOperands()) {
    if (!isa<RankedTensorType>(operand.getType()))
      continue;
    if (Value root = traceBufferRoot(operand))
      addAccess(out, root, true, false);
  }
  return success();
}

bool BufferDependenceAnalysis::mayAlias(Value lhs, Value rhs) const {
  if (!lhs || !rhs)
    return true;
  if (lhs == rhs)
    return true;
  return aliasAnalysis.alias(lhs, rhs) != AliasResult::NoAlias;
}

} // namespace pipelinedag
} // namespace triton
} // namespace mlir
