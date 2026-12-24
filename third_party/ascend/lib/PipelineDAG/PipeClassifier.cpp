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

#include "ascend/include/PipelineDAG/PipeClassifier.h"

#include "ascend/include/PipelineDAG/BufferDependence.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;

namespace mlir {
namespace triton {
namespace pipelinedag {

namespace {

bool hasTensorResult(Operation *op) {
  return llvm::any_of(op->getResultTypes(),
                      [](Type type) { return isa<RankedTensorType>(type); });
}

} // namespace

bool isSyncOrBarrier(Operation *op) {
  if (!op)
    return false;
  StringRef name = op->getName().getStringRef();
  if (name == "gpu.barrier")
    return true;
  if (name.starts_with("hivm.hir.sync_"))
    return true;
  return name == "hivm.hir.set_flag" || name == "hivm.hir.wait_flag" ||
         name == "hivm.hir.try_wait" || name == "hivm.hir.pipe_barrier" ||
         name == "hivm.hir.create_sync_block_lock";
}

bool isAlwaysPinnedGlue(Operation *op) {
  return isa<memref::AllocOp, memref::AllocaOp, memref::DeallocOp,
             memref::GetGlobalOp, bufferization::AllocTensorOp>(op);
}

OpClass classifyOp(Operation *op) {
  OpClass result;
  if (!op) {
    result.reason = "null operation";
    return result;
  }

  if (isSyncOrBarrier(op)) {
    result.reason = "synchronization/barrier operation";
    return result;
  }

  if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(op)) {
    result.kind = OpClassKind::Structural;
    return result;
  }

  if (isa<linalg::MatmulOp, linalg::BatchMatmulOp>(op)) {
    result.kind = OpClassKind::Instruction;
    result.pipe = Pipe::Cube;
    return result;
  }

  if (isa<linalg::FillOp>(op)) {
    result.reason = "linalg.fill pipe is context-dependent";
    return result;
  }

  if (isa<linalg::TransposeOp>(op)) {
    result.reason = "linalg.transpose pipe is not classified";
    return result;
  }

  if (isa<linalg::GenericOp, linalg::MapOp, linalg::ReduceOp,
          linalg::BroadcastOp>(op)) {
    if (hasTensorResult(op)) {
      result.kind = OpClassKind::Instruction;
      result.pipe = Pipe::Vector;
      return result;
    }
    result.reason = "linalg compute without tensor result";
    return result;
  }

  if (isa<linalg::LinalgOp>(op)) {
    result.reason = "unclassified linalg operation";
    return result;
  }

  if (isa<arith::ConstantOp>(op)) {
    result.kind = OpClassKind::Glue;
    return result;
  }

  if (isa<math::MathDialect>(op->getDialect()) ||
      isa<arith::ArithDialect>(op->getDialect())) {
    if (hasTensorResult(op)) {
      result.kind = OpClassKind::Instruction;
      result.pipe = Pipe::Vector;
      return result;
    }
    result.kind = OpClassKind::Glue;
    return result;
  }

  if (isa<memref::AllocOp, memref::AllocaOp, memref::DeallocOp,
          memref::GetGlobalOp, memref::SubViewOp, memref::ReinterpretCastOp,
          memref::CastOp, memref::ViewOp, memref::MemorySpaceCastOp,
          memref::DimOp, tensor::EmptyOp, tensor::ExtractSliceOp,
          tensor::CollapseShapeOp, tensor::ExpandShapeOp, tensor::CastOp,
          tensor::DimOp, bufferization::ToTensorOp, bufferization::ToMemrefOp,
          bufferization::AllocTensorOp>(op)) {
    result.kind = OpClassKind::Glue;
    return result;
  }

  if (isa<memref::CopyOp>(op)) {
    auto copy = cast<memref::CopyOp>(op);
    BufferLocation source = getBufferLocation(copy.getSource());
    BufferLocation target = getBufferLocation(copy.getTarget());
    if (source == BufferLocation::Global && target == BufferLocation::Local) {
      result.kind = OpClassKind::Instruction;
      result.pipe = Pipe::Mte2;
      return result;
    }
    if (source == BufferLocation::Local && target == BufferLocation::Global) {
      result.kind = OpClassKind::Instruction;
      result.pipe = Pipe::Mte3;
      return result;
    }
    result.reason =
        "memref.copy with unknown or unsupported buffer direction";
    return result;
  }

  if (isa<bufferization::MaterializeInDestinationOp>(op)) {
    result.reason = "bufferization materialization pipe is not classified";
    return result;
  }

  result.reason = "unsupported operation";
  return result;
}

} // namespace pipelinedag
} // namespace triton
} // namespace mlir
