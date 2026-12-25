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

#include "ascend/include/PipelineDAG/DAGWriteback.h"

#include <cstddef>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"

namespace mlir {
namespace triton {
namespace pipelinedag {

namespace {

enum class OpRole { Instruction, Structural, PinnedGlue, PrivateGlue };

struct BlockPlan {
  llvm::DenseMap<Operation *, OpRole> roles;
  llvm::DenseMap<Operation *, uint32_t> nodeOf;  // op -> Node id
  llvm::DenseMap<Operation *, uint32_t> glueOwner; // glue op -> owner Node id
  llvm::DenseMap<Operation *, Glue *> glueOf;      // glue op -> Glue entry
};

bool isTerminator(Operation *op) {
  return op->hasTrait<OpTrait::IsTerminator>();
}

LogicalResult collectRoles(FunctionDAG &function, Region &region,
                           BlockPlan &plan) {
  Block *block = region.block;
  for (uint32_t nodeId : region.nodes) {
    const Node &node = function.nodes[nodeId];
    if (node.kind == NodeKind::PipeProxy)
      continue;
    if (!node.op || node.op->getBlock() != block) {
      if (node.op)
        node.op->emitError() << "pipeline DAG writeback: node #" << node.id
                             << " does not belong to its region block";
      return failure();
    }
    plan.roles[node.op] = node.kind == NodeKind::Structural
                              ? OpRole::Structural
                              : OpRole::Instruction;
    plan.nodeOf[node.op] = nodeId;
  }

  for (Glue &glue : region.glue) {
    if (!glue.op || glue.op->getBlock() != block) {
      if (glue.op)
        glue.op->emitError() << "pipeline DAG writeback: glue #" << glue.id
                             << " does not belong to its region block";
      return failure();
    }
    if (glue.owner == kInvalidId) {
      plan.roles[glue.op] = OpRole::PinnedGlue;
    } else {
      plan.roles[glue.op] = OpRole::PrivateGlue;
      plan.glueOwner[glue.op] = glue.owner;
    }
    plan.glueOf[glue.op] = &glue;
  }
  return success();
}

/// Instructions must stay inside the contiguous run of non-anchor ops they
/// were built in, otherwise they would cross a structural node or pinned glue.
/// A private glue whose owner ended up in another run is promoted to an anchor.
void fixAnchorSet(const FunctionDAG &function, ArrayRef<Operation *> ops,
                  const BlockPlan &plan,
                  llvm::DenseMap<Operation *, bool> &anchor) {
  bool changed = true;
  while (changed) {
    changed = false;

    llvm::DenseMap<Operation *, int> runOf;
    int run = 0;
    for (Operation *op : ops) {
      if (anchor.lookup(op)) {
        ++run;
        continue;
      }
      runOf[op] = run;
    }

    for (Operation *op : ops) {
      if (plan.roles.lookup(op) != OpRole::PrivateGlue || anchor.lookup(op))
        continue;
      Operation *ownerOp = function.nodes[plan.glueOwner.lookup(op)].op;
      if (runOf.lookup(ownerOp) != runOf.lookup(op)) {
        anchor[op] = true;
        changed = true;
      }
    }
  }
}

LogicalResult verifyBlockOrder(Block &block) {
  llvm::DenseMap<Operation *, unsigned> position;
  unsigned index = 0;
  for (Operation &op : block)
    position[&op] = index++;

  for (Operation &op : block) {
    for (Value operand : op.getOperands()) {
      Operation *def = operand.getDefiningOp();
      if (!def || def->getBlock() != &block)
        continue;
      if (position.lookup(def) >= position.lookup(&op)) {
        op.emitError() << "pipeline DAG writeback: reordering broke dominance "
                          "of an operand defined in the same block";
        return failure();
      }
    }
  }
  return success();
}

void refreshSeq(Block &block, BlockPlan &plan, Region &region,
                FunctionDAG &function) {
  uint32_t seq = 0;
  for (Operation &op : block) {
    if (isTerminator(&op))
      continue;
    auto nodeIt = plan.nodeOf.find(&op);
    if (nodeIt != plan.nodeOf.end()) {
      function.nodes[nodeIt->second].seq = seq;
    } else {
      auto glueIt = plan.glueOf.find(&op);
      if (glueIt != plan.glueOf.end())
        glueIt->second->seq = seq;
    }
    ++seq;
  }

  for (uint32_t nodeId : region.nodes) {
    Node &node = function.nodes[nodeId];
    if (node.kind == NodeKind::PipeProxy)
      node.seq = function.nodes[node.owner].seq;
  }
}

LogicalResult writeBackRegion(FunctionDAG &function, Region &region,
                              bool &changed) {
  Block *block = region.block;
  if (!block || block->empty())
    return success();

  BlockPlan plan;
  if (failed(collectRoles(function, region, plan)))
    return failure();

  llvm::SmallVector<Operation *, 32> ops;
  for (Operation &op : *block) {
    if (isTerminator(&op))
      continue;
    if (!plan.roles.count(&op)) {
      op.emitError() << "pipeline DAG writeback: operation is not part of the "
                        "region DAG";
      return failure();
    }
    ops.push_back(&op);
  }

  llvm::DenseMap<Operation *, bool> anchor;
  for (Operation *op : ops) {
    OpRole role = plan.roles.lookup(op);
    anchor[op] = role == OpRole::Structural || role == OpRole::PinnedGlue;
  }
  fixAnchorSet(function, ops, plan, anchor);

  struct Unit {
    Operation *owner = nullptr;
    llvm::SmallVector<Operation *, 4> ops;
  };

  llvm::SmallVector<Operation *, 32> desired;
  bool blockChanged = false;

  size_t i = 0;
  while (i < ops.size()) {
    if (anchor.lookup(ops[i])) {
      desired.push_back(ops[i]);
      ++i;
      continue;
    }

    size_t end = i;
    while (end < ops.size() && !anchor.lookup(ops[end]))
      ++end;

    llvm::SmallVector<Unit, 8> units;
    llvm::DenseMap<Operation *, size_t> unitOfInstr;
    for (size_t k = i; k < end; ++k) {
      if (plan.roles.lookup(ops[k]) != OpRole::Instruction)
        continue;
      Unit unit;
      unit.owner = ops[k];
      unit.ops.push_back(ops[k]);
      unitOfInstr[ops[k]] = units.size();
      units.push_back(std::move(unit));
    }

    for (size_t k = i; k < end; ++k) {
      if (plan.roles.lookup(ops[k]) != OpRole::PrivateGlue)
        continue;
      Operation *ownerOp = function.nodes[plan.glueOwner.lookup(ops[k])].op;
      auto unitIt = unitOfInstr.find(ownerOp);
      if (unitIt == unitOfInstr.end()) {
        ops[k]->emitError()
            << "pipeline DAG writeback: private glue has no owner in its run";
        return failure();
      }
      Unit &unit = units[unitIt->second];
      // Keep the owner last so the glue precedes it; iterating in block order
      // preserves the relative order of multiple private glue ops.
      unit.ops.insert(unit.ops.end() - 1, ops[k]);
    }

    llvm::stable_sort(units, [&](const Unit &lhs, const Unit &rhs) {
      return function.nodes[plan.nodeOf.lookup(lhs.owner)].seq <
             function.nodes[plan.nodeOf.lookup(rhs.owner)].seq;
    });

    bool runChanged = false;
    size_t unitIndex = 0;
    for (size_t k = i; k < end; ++k) {
      if (plan.roles.lookup(ops[k]) != OpRole::Instruction)
        continue;
      if (units[unitIndex++].owner != ops[k]) {
        runChanged = true;
        break;
      }
    }

    if (!runChanged) {
      for (size_t k = i; k < end; ++k)
        desired.push_back(ops[k]);
    } else {
      blockChanged = true;
      for (const Unit &unit : units)
        desired.append(unit.ops.begin(), unit.ops.end());
    }
    i = end;
  }

  if (!blockChanged)
    return success();

  Operation *terminator =
      block->empty() || !isTerminator(&block->back()) ? nullptr : &block->back();
  for (Operation *op : desired) {
    if (terminator)
      op->moveBefore(terminator);
    else
      op->moveBefore(block, block->end());
  }

  if (failed(verifyBlockOrder(*block)))
    return failure();

  refreshSeq(*block, plan, region, function);
  changed = true;
  return success();
}

} // namespace

LogicalResult writeBackDAG(PipelineDAG &dag, bool *changed) {
  bool anyChanged = false;
  for (FunctionDAG &function : dag.functions) {
    for (Region &region : function.regions) {
      if (failed(writeBackRegion(function, region, anyChanged)))
        return failure();
    }
  }
  if (changed)
    *changed = anyChanged;
  return success();
}

} // namespace pipelinedag
} // namespace triton
} // namespace mlir
