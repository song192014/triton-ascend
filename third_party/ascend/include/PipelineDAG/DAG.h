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

#ifndef TRITON_ASCEND_PIPELINE_DAG_DAG_H
#define TRITON_ASCEND_PIPELINE_DAG_DAG_H

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"

namespace mlir {
namespace triton {
namespace pipelinedag {

constexpr uint32_t kInvalidId = std::numeric_limits<uint32_t>::max();

enum class Pipe : uint8_t {
  Cube = 0,
  Vector,
  Mte1,
  Mte2,
  Mte3,
  Fixpipe,
  Scalar,
  Unknown,
};

enum class NodeKind : uint8_t { Instruction, Structural, PipeProxy };

enum class EdgeKind : uint8_t {
  Ssa,
  MemoryRaw,
  MemoryWar,
  MemoryWaw,
  PipeOrder,
};

enum class EdgeStrength : uint8_t { Must, May };

enum class RegionKind : uint8_t {
  Function,
  ForBody,
  WhileBefore,
  WhileAfter,
  IfThen,
  IfElse,
  Generic,
};

inline constexpr uint32_t pipeBit(Pipe p) {
  return 1u << static_cast<unsigned>(p);
}

inline const char *pipeName(Pipe p) {
  switch (p) {
  case Pipe::Cube:
    return "cube";
  case Pipe::Vector:
    return "vector";
  case Pipe::Mte1:
    return "mte1";
  case Pipe::Mte2:
    return "mte2";
  case Pipe::Mte3:
    return "mte3";
  case Pipe::Fixpipe:
    return "fixpipe";
  case Pipe::Scalar:
    return "scalar";
  case Pipe::Unknown:
    return "unknown";
  }
  return "unknown";
}

inline const char *pipeDisplayName(Pipe p) {
  switch (p) {
  case Pipe::Cube:
    return "Cube";
  case Pipe::Vector:
    return "Vector";
  case Pipe::Mte1:
    return "MTE1";
  case Pipe::Mte2:
    return "MTE2";
  case Pipe::Mte3:
    return "MTE3";
  case Pipe::Fixpipe:
    return "Fixpipe";
  case Pipe::Scalar:
    return "Scalar";
  case Pipe::Unknown:
    return "Unknown";
  }
  return "Unknown";
}

inline const char *nodeKindName(NodeKind k) {
  switch (k) {
  case NodeKind::Instruction:
    return "instruction";
  case NodeKind::Structural:
    return "structural";
  case NodeKind::PipeProxy:
    return "pipe_proxy";
  }
  return "instruction";
}

inline const char *edgeKindName(EdgeKind k) {
  switch (k) {
  case EdgeKind::Ssa:
    return "ssa";
  case EdgeKind::MemoryRaw:
    return "memory_raw";
  case EdgeKind::MemoryWar:
    return "memory_war";
  case EdgeKind::MemoryWaw:
    return "memory_waw";
  case EdgeKind::PipeOrder:
    return "pipe_order";
  }
  return "ssa";
}

inline const char *edgeStrengthName(EdgeStrength s) {
  return s == EdgeStrength::Must ? "must" : "may";
}

inline const char *regionKindName(RegionKind k) {
  switch (k) {
  case RegionKind::Function:
    return "function";
  case RegionKind::ForBody:
    return "for-body";
  case RegionKind::WhileBefore:
    return "while-before";
  case RegionKind::WhileAfter:
    return "while-after";
  case RegionKind::IfThen:
    return "if-then";
  case RegionKind::IfElse:
    return "if-else";
  case RegionKind::Generic:
    return "region";
  }
  return "region";
}

struct Node {
  uint32_t id = kInvalidId;
  NodeKind kind = NodeKind::Instruction;
  Operation *op = nullptr;

  std::string opName;
  std::string label;

  Pipe pipe = Pipe::Unknown;
  uint32_t pipeMask = 0;
  uint32_t owner = kInvalidId;

  uint32_t seq = 0;
  std::string loc;

  std::vector<uint32_t> support;
  std::vector<uint32_t> pinnedDeps;
};

struct Edge {
  uint32_t src = kInvalidId;
  uint32_t dst = kInvalidId;
  EdgeKind kind = EdgeKind::Ssa;
  EdgeStrength strength = EdgeStrength::Must;
  uint32_t distance = 0;
  std::string provenance;
};

struct Glue {
  uint32_t id = kInvalidId;
  Operation *op = nullptr;
  std::string opName;
  std::string loc;
  uint32_t seq = 0;
  // kInvalidId means pinned; otherwise this glue is private to that instruction.
  uint32_t owner = kInvalidId;
};

struct LoopInfo {
  std::string lower;
  std::string upper;
  std::string step;
  std::vector<std::string> iterArgs;
};

struct Region {
  uint32_t id = kInvalidId;
  uint32_t parent = kInvalidId;
  uint32_t ownerNode = kInvalidId;
  RegionKind kind = RegionKind::Generic;
  Block *block = nullptr;
  uint32_t pipeMask = 0;

  std::vector<uint32_t> nodes;
  std::vector<uint32_t> children;

  std::vector<Edge> edges;
  std::vector<Edge> carriedEdges;
  std::vector<Glue> glue;

  std::optional<LoopInfo> loopInfo;
};

struct FunctionDAG {
  std::string name;
  std::vector<Region> regions;
  std::vector<Node> nodes;
  uint32_t rootRegion = kInvalidId;
};

struct PipelineDAG {
  std::string moduleName;
  std::vector<FunctionDAG> functions;
};

} // namespace pipelinedag
} // namespace triton
} // namespace mlir

#endif // TRITON_ASCEND_PIPELINE_DAG_DAG_H
