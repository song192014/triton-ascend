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

#ifndef TRITON_ASCEND_PIPELINE_DAG_WRITEBACK_H
#define TRITON_ASCEND_PIPELINE_DAG_WRITEBACK_H

#include "mlir/Support/LogicalResult.h"

#include "ascend/include/PipelineDAG/DAG.h"

namespace mlir {
namespace triton {
namespace pipelinedag {

/// Write the order recorded in `dag` back to the MLIR IR.
///
/// The DAG is the single source of truth for the order of instructions inside
/// each region: `Node::seq` is their target position.  This is the counterpart
/// of the M1 consumption contract:
///
///   - only `Instruction` nodes are reordered, by ascending `seq`;
///   - `Structural` nodes and `PipeProxy` nodes never move;
///   - pinned glue (`Glue::owner == kInvalidId`) never moves and acts as a
///     barrier: instructions cannot be reordered across it;
///   - private glue (`Glue::owner != kInvalidId`) moves together with its
///     owner instruction, immediately before it, preserving relative order;
///   - the block terminator always stays last;
///   - instructions stay inside the region/run they were built in.
///
/// When the DAG has not been transformed the IR is left untouched, so an
/// analysis + writeback round-trip is the identity.  After reordering the
/// per-block `seq` fields are refreshed to match the new IR, and every block is
/// checked for same-block dominance violations.  Edge sets of `dag` (notably
/// `PipeOrder`) are not rewritten: callers that need a consistent graph after
/// writeback should rebuild it from the module.
///
/// `changed`, when non-null, is set to whether any block was actually
/// reordered.
LogicalResult writeBackDAG(PipelineDAG &dag, bool *changed = nullptr);

} // namespace pipelinedag
} // namespace triton
} // namespace mlir

#endif // TRITON_ASCEND_PIPELINE_DAG_WRITEBACK_H
