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

#include "ascend/include/PipelineDAG/DAGBuilder.h"

#include <algorithm>
#include <numeric>
#include <optional>
#include <tuple>
#include <utility>

#include "ascend/include/PipelineDAG/BufferDependence.h"
#include "ascend/include/PipelineDAG/PipeClassifier.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Region.h"

namespace mlir {
namespace triton {
namespace pipelinedag {

namespace {

std::string locationToString(Operation *op) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << op->getLoc();
  os.flush();
  return text;
}

std::string valueToString(Value value) {
  std::string text;
  llvm::raw_string_ostream os(text);
  value.print(os);
  os.flush();
  return text;
}

bool isDefinedInside(Value value, mlir::Region *region) {
  if (auto arg = dyn_cast<BlockArgument>(value))
    return region->isAncestor(arg.getOwner()->getParent());
  Operation *def = value.getDefiningOp();
  return def && region->isAncestor(def->getParentRegion());
}

void collectExternalUsesInRegion(mlir::Region *nested,
                                 mlir::Region *boundary,
                                 llvm::SetVector<Value> &out) {
  for (Block &block : *nested) {
    for (Operation &op : block) {
      for (Value operand : op.getOperands()) {
        if (!isDefinedInside(operand, boundary))
          out.insert(operand);
      }
      for (mlir::Region &inner : op.getRegions())
        collectExternalUsesInRegion(&inner, boundary, out);
    }
  }
}

void collectExternalUses(mlir::Region *region, llvm::SetVector<Value> &out) {
  collectExternalUsesInRegion(region, region, out);
}

void mergeAccess(BufferAccessList &out, const BufferAccess &in) {
  for (BufferAccess &access : out) {
    if (access.buffer == in.buffer) {
      access.read |= in.read;
      access.write |= in.write;
      return;
    }
  }
  out.push_back(in);
}

LogicalResult collectRegionBufferAccesses(
    const FunctionDAG &function, uint32_t regionId,
    const BufferDependenceAnalysis &analysis, BufferAccessList &out) {
  const Region &region = function.regions[regionId];
  for (uint32_t nodeId : region.nodes) {
    const Node &node = function.nodes[nodeId];
    if (node.kind == NodeKind::Instruction) {
      BufferAccessList accesses;
      if (failed(analysis.collectAccesses(node.op, accesses)))
        return failure();
      for (const BufferAccess &access : accesses)
        mergeAccess(out, access);
      continue;
    }
    if (node.kind != NodeKind::Structural)
      continue;
    for (uint32_t childId : region.children) {
      if (function.regions[childId].ownerNode != nodeId)
        continue;
      if (failed(collectRegionBufferAccesses(function, childId, analysis, out)))
        return failure();
    }
  }
  return success();
}

std::optional<LoopInfo> makeLoopInfo(Operation *op) {
  if (auto forOp = dyn_cast<scf::ForOp>(op)) {
    LoopInfo info;
    info.lower = valueToString(forOp.getLowerBound());
    info.upper = valueToString(forOp.getUpperBound());
    info.step = valueToString(forOp.getStep());
    for (Value init : forOp.getInitArgs())
      info.iterArgs.push_back(valueToString(init));
    return info;
  }
  if (auto whileOp = dyn_cast<scf::WhileOp>(op)) {
    LoopInfo info;
    for (Value arg : whileOp.getBeforeArguments())
      info.iterArgs.push_back(valueToString(arg));
    return info;
  }
  return std::nullopt;
}

void getControlFlowRegions(
    Operation *op,
    llvm::SmallVectorImpl<std::pair<mlir::Region *, RegionKind>> &out) {
  if (auto forOp = dyn_cast<scf::ForOp>(op)) {
    if (!forOp.getRegion().empty())
      out.push_back({&forOp.getRegion(), RegionKind::ForBody});
    return;
  }
  if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
    if (!ifOp.getThenRegion().empty())
      out.push_back({&ifOp.getThenRegion(), RegionKind::IfThen});
    if (!ifOp.getElseRegion().empty())
      out.push_back({&ifOp.getElseRegion(), RegionKind::IfElse});
    return;
  }
  if (auto whileOp = dyn_cast<scf::WhileOp>(op)) {
    if (!whileOp.getBefore().empty())
      out.push_back({&whileOp.getBefore(), RegionKind::WhileBefore});
    if (!whileOp.getAfter().empty())
      out.push_back({&whileOp.getAfter(), RegionKind::WhileAfter});
  }
}

} // namespace

DAGBuilder::DAGBuilder(ModuleOp module, AliasAnalysis &aliasAnalysis)
    : module(module), aliasAnalysis(aliasAnalysis) {}

FailureOr<PipelineDAG> DAGBuilder::build() {
  PipelineDAG dag;
  if (auto name = module->getAttrOfType<StringAttr>("sym_name"))
    dag.moduleName = name.getValue().str();

  for (func::FuncOp func : module.getOps<func::FuncOp>()) {
    if (func.isDeclaration())
      continue;
    FunctionDAG function;
    function.name = func.getSymName().str();
    if (failed(buildFunction(function, func)))
      return failure();
    dag.functions.push_back(std::move(function));
  }
  return dag;
}

LogicalResult DAGBuilder::buildFunction(FunctionDAG &function,
                                        func::FuncOp func) {
  if (!func.getBody().hasOneBlock()) {
    func.emitError()
        << "pipeline DAG: multi-block function regions are not supported";
    return failure();
  }

  Region root;
  root.id = 0;
  root.kind = RegionKind::Function;
  root.block = &func.getBody().front();
  function.rootRegion = root.id;
  function.regions.push_back(std::move(root));
  return buildBlock(func.getBody().front(), function, function.rootRegion);
}

LogicalResult DAGBuilder::buildBlock(Block &block, FunctionDAG &function,
                                     uint32_t regionId) {
  llvm::DenseMap<Operation *, uint32_t> opToNode;
  llvm::DenseMap<Operation *, uint32_t> glueId;
  llvm::SmallVector<std::pair<Operation *, uint32_t>, 16> consumers;
  llvm::SmallVector<std::pair<Operation *, uint32_t>, 4> structuralNodes;
  uint32_t seq = 0;

  {
    Region &region = function.regions[regionId];
    for (Operation &op : block.getOperations()) {
      uint32_t opSeq = seq++;
      if (op.hasTrait<OpTrait::IsTerminator>())
        continue;

      OpClass opClass = classifyOp(&op);
      if (opClass.kind == OpClassKind::Unsupported) {
        op.emitError() << "pipeline DAG: " << opClass.reason << " ("
                       << op.getName() << ")";
        return failure();
      }
      if (opClass.kind == OpClassKind::Glue) {
        Glue glue;
        glue.id = region.glue.size();
        glue.op = &op;
        glue.opName = op.getName().getStringRef().str();
        glue.loc = locationToString(&op);
        glue.seq = opSeq;
        glueId[&op] = glue.id;
        region.glue.push_back(std::move(glue));
        continue;
      }

      Node node;
      node.id = function.nodes.size();
      node.kind = opClass.kind == OpClassKind::Structural
                      ? NodeKind::Structural
                      : NodeKind::Instruction;
      node.op = &op;
      node.opName = op.getName().getStringRef().str();
      node.label = node.opName;
      node.pipe = opClass.kind == OpClassKind::Instruction ? opClass.pipe
                                                           : Pipe::Unknown;
      node.seq = opSeq;
      node.loc = locationToString(&op);
      function.nodes.push_back(std::move(node));
      region.nodes.push_back(function.nodes.back().id);
      opToNode[&op] = function.nodes.back().id;
      consumers.emplace_back(&op, function.nodes.back().id);
      if (opClass.kind == OpClassKind::Structural)
        structuralNodes.emplace_back(&op, function.nodes.back().id);
    }
  }

  // Glue ownership: private to a single instruction or pinned.
  for (Glue &glue : function.regions[regionId].glue) {
    bool pinned = isAlwaysPinnedGlue(glue.op);
    llvm::SmallDenseSet<uint32_t, 4> owners;
    llvm::SmallVector<Operation *, 8> worklist;
    llvm::SmallDenseSet<Operation *, 8> visited;
    for (Operation *user : glue.op->getUsers())
      worklist.push_back(user);

    while (!worklist.empty()) {
      Operation *user = worklist.pop_back_val();
      if (!visited.insert(user).second)
        continue;
      if (auto nodeIt = opToNode.find(user); nodeIt != opToNode.end()) {
        if (function.nodes[nodeIt->second].kind == NodeKind::Instruction)
          owners.insert(nodeIt->second);
        else
          pinned = true;
        continue;
      }
      if (glueId.count(user)) {
        for (Operation *next : user->getUsers())
          worklist.push_back(next);
        continue;
      }
      pinned = true;
    }

    if (!pinned && owners.size() == 1)
      glue.owner = *owners.begin();
    else
      glue.owner = kInvalidId;

    if (glue.owner != kInvalidId)
      function.nodes[glue.owner].support.push_back(glue.id);
  }

  // Build child regions recursively and add per-pipe proxy nodes.
  for (auto [op, nodeId] : structuralNodes) {
    llvm::SmallVector<std::pair<mlir::Region *, RegionKind>, 2> childRegions;
    getControlFlowRegions(op, childRegions);
    std::optional<LoopInfo> loopInfo = makeLoopInfo(op);

    for (auto [mlirRegion, kind] : childRegions) {
      if (!mlirRegion->hasOneBlock()) {
        op->emitError()
            << "pipeline DAG: multi-block structural regions are not supported";
        return failure();
      }
      Region child;
      child.id = function.regions.size();
      child.parent = regionId;
      child.ownerNode = nodeId;
      child.kind = kind;
      child.block = &mlirRegion->front();
      if (loopInfo)
        child.loopInfo = *loopInfo;
      uint32_t childId = child.id;
      function.regions.push_back(std::move(child));
      function.regions[regionId].children.push_back(childId);
      if (failed(buildBlock(*function.regions[childId].block, function,
                            childId)))
        return failure();
    }

    uint32_t pipeMask = 0;
    for (uint32_t childId : function.regions[regionId].children) {
      if (function.regions[childId].ownerNode == nodeId)
        pipeMask |= function.regions[childId].pipeMask;
    }
    function.nodes[nodeId].pipeMask = pipeMask;

    for (unsigned pipeIndex = 0;
         pipeIndex < static_cast<unsigned>(Pipe::Unknown); ++pipeIndex) {
      if (!(pipeMask & (1u << pipeIndex)))
        continue;
      Node proxy;
      proxy.id = function.nodes.size();
      proxy.kind = NodeKind::PipeProxy;
      proxy.op = op;
      proxy.opName = op->getName().getStringRef().str();
      proxy.label = "S" + std::to_string(nodeId) + "." +
                    pipeName(static_cast<Pipe>(pipeIndex));
      proxy.pipe = static_cast<Pipe>(pipeIndex);
      proxy.owner = nodeId;
      proxy.seq = function.nodes[nodeId].seq;
      proxy.loc = function.nodes[nodeId].loc;
      function.nodes.push_back(std::move(proxy));
      function.regions[regionId].nodes.push_back(function.nodes.back().id);
    }
  }

  Region &region = function.regions[regionId];

  // SSA dependencies through glue, plus pinned-glue dependencies. Structural
  // nodes also depend on values captured by their child regions.
  for (auto [op, nodeId] : consumers) {
    llvm::SmallVector<Value, 8> values(op->getOperands().begin(),
                                       op->getOperands().end());
    if (function.nodes[nodeId].kind == NodeKind::Structural) {
      for (uint32_t childId : region.children) {
        if (function.regions[childId].ownerNode != nodeId)
          continue;
        mlir::Region *childMLIRRegion =
            function.regions[childId].block->getParent();
        llvm::SetVector<Value> externalUses;
        collectExternalUses(childMLIRRegion, externalUses);
        values.append(externalUses.begin(), externalUses.end());
      }
    }

    llvm::SmallDenseSet<uint32_t, 8> sources;
    llvm::SmallDenseSet<uint32_t, 8> pinnedDeps;
    llvm::SmallVector<Value, 8> worklist(values.begin(), values.end());
    llvm::SmallDenseSet<Operation *, 8> visitedGlue;

    while (!worklist.empty()) {
      Value value = worklist.pop_back_val();
      Operation *def = value.getDefiningOp();
      if (!def)
        continue;

      if (auto nodeIt = opToNode.find(def); nodeIt != opToNode.end()) {
        if (nodeIt->second != nodeId)
          sources.insert(nodeIt->second);
        continue;
      }

      auto glueIt = glueId.find(def);
      if (glueIt == glueId.end())
        continue;
      if (!visitedGlue.insert(def).second)
        continue;

      if (region.glue[glueIt->second].owner != nodeId)
        pinnedDeps.insert(glueIt->second);
      for (Value operand : def->getOperands())
        worklist.push_back(operand);
    }

    for (uint32_t source : sources) {
      Edge edge;
      edge.src = source;
      edge.dst = nodeId;
      edge.kind = EdgeKind::Ssa;
      edge.strength = EdgeStrength::Must;
      region.edges.push_back(std::move(edge));
    }

    Node &node = function.nodes[nodeId];
    node.pinnedDeps.assign(pinnedDeps.begin(), pinnedDeps.end());
    std::sort(node.pinnedDeps.begin(), node.pinnedDeps.end());
  }

  // Loop-carried iter_arg/yield edges for for-body regions.
  if (region.ownerNode != kInvalidId) {
    const Node &owner = function.nodes[region.ownerNode];
    if (auto forOp = dyn_cast<scf::ForOp>(owner.op);
        forOp && region.kind == RegionKind::ForBody) {
      auto collectProducers = [&](Value value,
                                  llvm::SmallDenseSet<uint32_t, 8> &out) {
        llvm::SmallVector<Value, 8> worklist{value};
        llvm::SmallDenseSet<Operation *, 8> visitedGlue;
        while (!worklist.empty()) {
          Value current = worklist.pop_back_val();
          Operation *def = current.getDefiningOp();
          if (!def)
            continue;
          if (auto nodeIt = opToNode.find(def); nodeIt != opToNode.end()) {
            out.insert(nodeIt->second);
            continue;
          }
          auto glueIt = glueId.find(def);
          if (glueIt == glueId.end() || !visitedGlue.insert(def).second)
            continue;
          for (Value operand : def->getOperands())
            worklist.push_back(operand);
        }
      };

      auto collectConsumers = [&](Value value,
                                  llvm::SmallDenseSet<uint32_t, 8> &out) {
        llvm::SmallVector<Operation *, 8> worklist;
        for (Operation *user : value.getUsers())
          worklist.push_back(user);
        llvm::SmallDenseSet<Operation *, 8> visited;
        while (!worklist.empty()) {
          Operation *user = worklist.pop_back_val();
          if (!visited.insert(user).second)
            continue;
          if (auto nodeIt = opToNode.find(user); nodeIt != opToNode.end()) {
            out.insert(nodeIt->second);
            continue;
          }
          if (glueId.count(user)) {
            for (Operation *next : user->getUsers())
              worklist.push_back(next);
          }
        }
      };

      for (auto [iterArg, yielded] :
           llvm::zip(forOp.getRegionIterArgs(), forOp.getYieldedValues())) {
        llvm::SmallDenseSet<uint32_t, 8> producers;
        llvm::SmallDenseSet<uint32_t, 8> loopConsumers;
        collectProducers(yielded, producers);
        collectConsumers(iterArg, loopConsumers);
        for (uint32_t producer : producers) {
          for (uint32_t consumer : loopConsumers) {
            if (producer == consumer)
              continue;
            Edge edge;
            edge.src = producer;
            edge.dst = consumer;
            edge.kind = EdgeKind::Ssa;
            edge.strength = EdgeStrength::Must;
            edge.distance = 1;
            region.carriedEdges.push_back(std::move(edge));
          }
        }
      }
    }
  }

  // Memory dependence edges. Structural nodes use the union of their child
  // regions' buffer accesses.
  BufferDependenceAnalysis bufferDependence(aliasAnalysis);
  llvm::SmallVector<std::pair<uint32_t, BufferAccessList>, 8> nodeAccesses;
  for (auto [op, nodeId] : consumers) {
    BufferAccessList accesses;
    if (function.nodes[nodeId].kind == NodeKind::Structural) {
      for (uint32_t childId : region.children) {
        if (function.regions[childId].ownerNode != nodeId)
          continue;
        if (failed(collectRegionBufferAccesses(function, childId,
                                               bufferDependence, accesses))) {
          op->emitError() << "pipeline DAG: failed to collect buffer accesses";
          return failure();
        }
      }
    } else if (failed(bufferDependence.collectAccesses(op, accesses))) {
      op->emitError() << "pipeline DAG: failed to collect buffer accesses";
      return failure();
    }
    nodeAccesses.emplace_back(nodeId, std::move(accesses));
  }

  llvm::DenseMap<Value, uint32_t> bufferIndex;
  llvm::SmallVector<Value, 8> buffers;
  for (const auto &entry : nodeAccesses) {
    for (const BufferAccess &access : entry.second) {
      if (!bufferIndex.count(access.buffer)) {
        bufferIndex[access.buffer] = buffers.size();
        buffers.push_back(access.buffer);
      }
    }
  }

  llvm::SmallVector<uint32_t, 8> parent(buffers.size());
  std::iota(parent.begin(), parent.end(), 0);
  auto findRoot = [&](uint32_t index) {
    while (parent[index] != index) {
      parent[index] = parent[parent[index]];
      index = parent[index];
    }
    return index;
  };
  for (uint32_t i = 0; i < buffers.size(); ++i) {
    for (uint32_t j = i + 1; j < buffers.size(); ++j) {
      if (!bufferDependence.mayAlias(buffers[i], buffers[j]))
        continue;
      uint32_t lhs = findRoot(i);
      uint32_t rhs = findRoot(j);
      if (lhs != rhs)
        parent[rhs] = lhs;
    }
  }

  struct AliasState {
    uint32_t lastWriter = kInvalidId;
    Value lastWriterBuffer;
    llvm::SmallVector<std::pair<uint32_t, Value>, 4> pendingReaders;
  };
  llvm::DenseMap<uint32_t, AliasState> states;

  auto addMemoryEdge = [&](uint32_t src, uint32_t dst, EdgeKind kind,
                           bool sameBuffer) {
    if (src == kInvalidId || src == dst)
      return;
    Edge edge;
    edge.src = src;
    edge.dst = dst;
    edge.kind = kind;
    edge.strength = sameBuffer ? EdgeStrength::Must : EdgeStrength::May;
    region.edges.push_back(std::move(edge));
  };

  for (const auto &entry : nodeAccesses) {
    uint32_t nodeId = entry.first;
    for (const BufferAccess &access : entry.second) {
      uint32_t bufferId = bufferIndex.lookup(access.buffer);
      uint32_t aliasClass = findRoot(bufferId);
      AliasState &state = states[aliasClass];

      if (access.read) {
        if (state.lastWriter != kInvalidId && state.lastWriter != nodeId)
          addMemoryEdge(state.lastWriter, nodeId, EdgeKind::MemoryRaw,
                        state.lastWriterBuffer == access.buffer);
        state.pendingReaders.emplace_back(nodeId, access.buffer);
      }

      if (access.write) {
        if (state.lastWriter != kInvalidId && state.lastWriter != nodeId)
          addMemoryEdge(state.lastWriter, nodeId, EdgeKind::MemoryWaw,
                        state.lastWriterBuffer == access.buffer);
        for (const auto &reader : state.pendingReaders) {
          if (reader.first != nodeId)
            addMemoryEdge(reader.first, nodeId, EdgeKind::MemoryWar,
                          reader.second == access.buffer);
        }
        state.lastWriter = nodeId;
        state.lastWriterBuffer = access.buffer;
        state.pendingReaders.clear();
      }
    }
  }

  // Pipe-order edges for every pipe in this region.
  for (unsigned pipeIndex = 0;
       pipeIndex < static_cast<unsigned>(Pipe::Unknown); ++pipeIndex) {
    llvm::SmallVector<uint32_t, 8> chain;
    for (uint32_t nodeId : region.nodes) {
      const Node &node = function.nodes[nodeId];
      if (node.kind != NodeKind::Instruction &&
          node.kind != NodeKind::PipeProxy)
        continue;
      if (static_cast<unsigned>(node.pipe) == pipeIndex)
        chain.push_back(nodeId);
    }
    std::sort(chain.begin(), chain.end(), [&](uint32_t lhs, uint32_t rhs) {
      const Node &ln = function.nodes[lhs];
      const Node &rn = function.nodes[rhs];
      return std::make_tuple(ln.seq, ln.id) <
             std::make_tuple(rn.seq, rn.id);
    });
    for (size_t i = 1; i < chain.size(); ++i) {
      Edge edge;
      edge.src = chain[i - 1];
      edge.dst = chain[i];
      edge.kind = EdgeKind::PipeOrder;
      edge.strength = EdgeStrength::Must;
      region.edges.push_back(std::move(edge));
    }
  }

  std::sort(region.edges.begin(), region.edges.end(),
            [](const Edge &lhs, const Edge &rhs) {
              return std::make_tuple(lhs.src, lhs.dst, lhs.kind, lhs.strength) <
                     std::make_tuple(rhs.src, rhs.dst, rhs.kind, rhs.strength);
            });
  region.edges.erase(
      std::unique(region.edges.begin(), region.edges.end(),
                  [](const Edge &lhs, const Edge &rhs) {
                    return lhs.src == rhs.src && lhs.dst == rhs.dst &&
                           lhs.kind == rhs.kind &&
                           lhs.strength == rhs.strength;
                  }),
      region.edges.end());

  uint32_t regionPipeMask = 0;
  for (uint32_t nodeId : region.nodes) {
    const Node &node = function.nodes[nodeId];
    if (node.kind == NodeKind::Instruction || node.kind == NodeKind::PipeProxy)
      regionPipeMask |= pipeBit(node.pipe);
    else if (node.kind == NodeKind::Structural)
      regionPipeMask |= node.pipeMask;
  }
  region.pipeMask = regionPipeMask;
  return success();
}

} // namespace pipelinedag
} // namespace triton
} // namespace mlir
