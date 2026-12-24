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

#include "ascend/include/PipelineDAG/DAGPrinter.h"

#include <algorithm>
#include <string>
#include <tuple>
#include <vector>

#include "llvm/Support/JSON.h"

using namespace mlir::triton::pipelinedag;

namespace {

using JsonVal = llvm::json::Value;

void printNode(llvm::json::OStream &os, const Node &node) {
  os.object([&] {
    os.attribute("id", static_cast<int64_t>(node.id));
    os.attribute("kind", JsonVal(nodeKindName(node.kind)));
    os.attribute("op", JsonVal(node.opName));
    os.attribute("label", JsonVal(node.label));
    if (node.pipe == Pipe::Unknown)
      os.attribute("pipe", JsonVal(nullptr));
    else
      os.attribute("pipe", JsonVal(pipeName(node.pipe)));
    if (node.kind == NodeKind::Structural) {
      os.attributeArray("pipeMask", [&] {
        for (unsigned i = 0; i < static_cast<unsigned>(Pipe::Unknown); ++i) {
          if (node.pipeMask & (1u << i))
            os.value(JsonVal(pipeName(static_cast<Pipe>(i))));
        }
      });
    } else {
      os.attribute("pipeMask", JsonVal(nullptr));
    }
    if (node.owner == kInvalidId)
      os.attribute("owner", JsonVal(nullptr));
    else
      os.attribute("owner", static_cast<int64_t>(node.owner));
    os.attribute("seq", static_cast<int64_t>(node.seq));
    os.attribute("loc", JsonVal(node.loc));
    os.attributeArray("support", [&] {
      for (uint32_t id : node.support)
        os.value(static_cast<int64_t>(id));
    });
    os.attributeArray("pinnedDeps", [&] {
      for (uint32_t id : node.pinnedDeps)
        os.value(static_cast<int64_t>(id));
    });
  });
}

void printEdge(llvm::json::OStream &os, const Edge &edge, bool withDistance) {
  os.object([&] {
    os.attribute("src", static_cast<int64_t>(edge.src));
    os.attribute("dst", static_cast<int64_t>(edge.dst));
    os.attribute("kind", JsonVal(edgeKindName(edge.kind)));
    os.attribute("strength", JsonVal(edgeStrengthName(edge.strength)));
    if (withDistance) {
      if (edge.distance == kInvalidId)
        os.attribute("distance", JsonVal("unknown"));
      else
        os.attribute("distance", static_cast<int64_t>(edge.distance));
    }
    if (!edge.provenance.empty())
      os.attribute("provenance", JsonVal(edge.provenance));
  });
}

void printGlue(llvm::json::OStream &os, const Glue &glue) {
  os.object([&] {
    os.attribute("id", static_cast<int64_t>(glue.id));
    os.attribute("op", JsonVal(glue.opName));
    os.attribute("loc", JsonVal(glue.loc));
    os.attribute("position", static_cast<int64_t>(glue.seq));
    if (glue.owner == kInvalidId)
      os.attribute("owner", JsonVal(nullptr));
    else
      os.attribute("owner", static_cast<int64_t>(glue.owner));
  });
}

void printLoopInfo(llvm::json::OStream &os, const Region &region) {
  if (!region.loopInfo) {
    os.attribute("loop", JsonVal(nullptr));
    return;
  }
  os.attributeObject("loop", [&] {
    os.attribute("lower", JsonVal(region.loopInfo->lower));
    os.attribute("upper", JsonVal(region.loopInfo->upper));
    os.attribute("step", JsonVal(region.loopInfo->step));
    os.attributeArray("iterArgs", [&] {
      for (const std::string &arg : region.loopInfo->iterArgs)
        os.value(JsonVal(arg));
    });
  });
}

void printRegion(llvm::json::OStream &os, const FunctionDAG &function,
                 const Region &region) {
  os.object([&] {
    os.attribute("id", static_cast<int64_t>(region.id));
    if (region.parent == kInvalidId)
      os.attribute("parent", JsonVal(nullptr));
    else
      os.attribute("parent", static_cast<int64_t>(region.parent));
    if (region.ownerNode == kInvalidId)
      os.attribute("ownerNode", JsonVal(nullptr));
    else
      os.attribute("ownerNode", static_cast<int64_t>(region.ownerNode));
    os.attribute("kind", JsonVal(regionKindName(region.kind)));
    printLoopInfo(os, region);

    std::vector<uint32_t> nodes(region.nodes.begin(), region.nodes.end());
    std::sort(nodes.begin(), nodes.end(), [&](uint32_t lhs, uint32_t rhs) {
      const Node &ln = function.nodes[lhs];
      const Node &rn = function.nodes[rhs];
      return std::make_tuple(ln.seq, ln.id) <
             std::make_tuple(rn.seq, rn.id);
    });
    os.attributeArray("nodes", [&] {
      for (uint32_t id : nodes)
        printNode(os, function.nodes[id]);
    });

    std::vector<Edge> edges(region.edges.begin(), region.edges.end());
    std::sort(edges.begin(), edges.end(), [](const Edge &lhs, const Edge &rhs) {
      return std::make_tuple(lhs.src, lhs.dst, lhs.kind, lhs.strength) <
             std::make_tuple(rhs.src, rhs.dst, rhs.kind, rhs.strength);
    });
    os.attributeArray("edges", [&] {
      for (const Edge &edge : edges)
        printEdge(os, edge, false);
    });

    std::vector<Edge> carried(region.carriedEdges.begin(),
                              region.carriedEdges.end());
    std::sort(carried.begin(), carried.end(),
              [](const Edge &lhs, const Edge &rhs) {
                return std::make_tuple(lhs.src, lhs.dst, lhs.kind, lhs.strength,
                                       lhs.distance) <
                       std::make_tuple(rhs.src, rhs.dst, rhs.kind, rhs.strength,
                                       rhs.distance);
              });
    os.attributeArray("carriedEdges", [&] {
      for (const Edge &edge : carried)
        printEdge(os, edge, true);
    });

    std::vector<Glue> glue(region.glue.begin(), region.glue.end());
    std::sort(glue.begin(), glue.end(), [](const Glue &lhs, const Glue &rhs) {
      return std::make_tuple(lhs.seq, lhs.id) <
             std::make_tuple(rhs.seq, rhs.id);
    });
    os.attributeArray("glue", [&] {
      for (const Glue &entry : glue)
        printGlue(os, entry);
    });
  });
}

void printFunction(llvm::json::OStream &os, const FunctionDAG &function) {
  os.object([&] {
    os.attribute("name", JsonVal(function.name));
    os.attributeArray("regions", [&] {
      for (const Region &region : function.regions)
        printRegion(os, function, region);
    });
  });
}

std::string dotEscape(llvm::StringRef text) {
  std::string out;
  out.reserve(text.size());
  for (char c : text) {
    switch (c) {
    case '\\':
      out += "\\\\";
      break;
    case '"':
      out += "\\\"";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      break;
    default:
      out += c;
      break;
    }
  }
  return out;
}

std::string dotPipeColor(Pipe pipe) {
  switch (pipe) {
  case Pipe::Cube:
    return "#dce8ff";
  case Pipe::Vector:
    return "#ffe8dc";
  case Pipe::Mte1:
    return "#e6f7ec";
  case Pipe::Mte2:
    return "#fff5d6";
  case Pipe::Mte3:
    return "#f3e4ff";
  default:
    return "#f0f0f0";
  }
}

std::string dotPipeMask(uint32_t mask) {
  std::string out;
  for (unsigned i = 0; i < static_cast<unsigned>(Pipe::Unknown); ++i) {
    if (!(mask & (1u << i)))
      continue;
    if (!out.empty())
      out += ",";
    out += pipeName(static_cast<Pipe>(i));
  }
  return out;
}

std::string dotNodeName(uint32_t functionIndex, uint32_t nodeId) {
  return "f" + std::to_string(functionIndex) + "_n" + std::to_string(nodeId);
}

std::string dotRegionCluster(uint32_t functionIndex, uint32_t regionId) {
  return "cluster_f" + std::to_string(functionIndex) + "_r" +
         std::to_string(regionId);
}

void printNodeDot(llvm::raw_ostream &os, uint32_t functionIndex,
                  const Node &node) {
  std::string label;
  if (node.kind == NodeKind::Instruction) {
    label = "#" + std::to_string(node.id) + " " + node.opName + "\npipe=" +
            pipeName(node.pipe) + "\nseq=" + std::to_string(node.seq);
  } else if (node.kind == NodeKind::Structural) {
    label = "#" + std::to_string(node.id) + " " + node.opName + "\npipes=" +
            dotPipeMask(node.pipeMask);
  } else {
    label = "S" + std::to_string(node.owner) + "." + pipeName(node.pipe);
  }

  os << "    " << dotNodeName(functionIndex, node.id) << " [label=\""
     << dotEscape(label) << "\"";
  if (node.kind == NodeKind::Instruction) {
    os << " shape=box style=\"rounded,filled\" fillcolor=\""
       << dotPipeColor(node.pipe) << "\"";
  } else if (node.kind == NodeKind::Structural) {
    os << " shape=diamond style=filled fillcolor=\"#eeeeee\"";
  } else {
    os << " shape=ellipse style=dashed fillcolor=\"white\"";
  }
  if (!node.loc.empty())
    os << " tooltip=\"" << dotEscape(node.loc) << "\"";
  os << "];\n";
}

void printEdgeDot(llvm::raw_ostream &os, uint32_t functionIndex,
                  const Edge &edge, bool carried) {
  std::string label;
  std::string color;
  std::string style;
  switch (edge.kind) {
  case EdgeKind::Ssa:
    label = "SSA";
    color = "black";
    style = "solid";
    break;
  case EdgeKind::MemoryRaw:
    label = "RAW";
    color = "red";
    style = "solid";
    break;
  case EdgeKind::MemoryWar:
    label = "WAR";
    color = "blue";
    style = "dashed";
    break;
  case EdgeKind::MemoryWaw:
    label = "WAW";
    color = "orange";
    style = "dotted";
    break;
  case EdgeKind::PipeOrder:
    label = "P";
    color = "gray50";
    style = "dashed";
    break;
  default:
    label = std::string(edgeKindName(edge.kind));
    color = "black";
    style = "solid";
    break;
  }
  if (carried) {
    label = "SSA d=";
    label += edge.distance == kInvalidId ? "?" : std::to_string(edge.distance);
    color = "brown";
    style = "dashdot";
  }
  if (edge.strength == EdgeStrength::May)
    label += " (may)";
  os << "    " << dotNodeName(functionIndex, edge.src) << " -> "
     << dotNodeName(functionIndex, edge.dst) << " [label=\""
     << dotEscape(label) << "\" color=\"" << color << "\" style=\"" << style
     << "\"];\n";
}

void printRegionDot(llvm::raw_ostream &os, const FunctionDAG &function,
                    uint32_t functionIndex, const Region &region,
                    bool includeCarried) {
  os << "  subgraph " << dotRegionCluster(functionIndex, region.id) << " {\n";
  std::string label = "region " + std::to_string(region.id) + ": " +
                      regionKindName(region.kind);
  if (region.ownerNode != kInvalidId)
    label += " (owner #" + std::to_string(region.ownerNode) + ")";
  if (region.loopInfo)
    label += "\nloop " + region.loopInfo->lower + ".." +
             region.loopInfo->upper + " step " + region.loopInfo->step;
  os << "    label=\"" << dotEscape(label) << "\";\n";
  os << "    style=rounded;\n";

  std::vector<uint32_t> nodes(region.nodes.begin(), region.nodes.end());
  std::sort(nodes.begin(), nodes.end(), [&](uint32_t lhs, uint32_t rhs) {
    const Node &ln = function.nodes[lhs];
    const Node &rn = function.nodes[rhs];
    return std::make_tuple(ln.seq, ln.id) <
           std::make_tuple(rn.seq, rn.id);
  });
  for (uint32_t nodeId : nodes)
    printNodeDot(os, functionIndex, function.nodes[nodeId]);

  std::vector<Edge> edges(region.edges.begin(), region.edges.end());
  std::sort(edges.begin(), edges.end(), [](const Edge &lhs, const Edge &rhs) {
    return std::make_tuple(lhs.src, lhs.dst, lhs.kind, lhs.strength) <
           std::make_tuple(rhs.src, rhs.dst, rhs.kind, rhs.strength);
  });
  for (const Edge &edge : edges)
    printEdgeDot(os, functionIndex, edge, false);

  if (includeCarried) {
    std::vector<Edge> carried(region.carriedEdges.begin(),
                              region.carriedEdges.end());
    std::sort(carried.begin(), carried.end(),
              [](const Edge &lhs, const Edge &rhs) {
                return std::make_tuple(lhs.src, lhs.dst, lhs.kind,
                                       lhs.strength, lhs.distance) <
                       std::make_tuple(rhs.src, rhs.dst, rhs.kind,
                                       rhs.strength, rhs.distance);
              });
    for (const Edge &edge : carried)
      printEdgeDot(os, functionIndex, edge, true);
  }

  for (uint32_t childId : region.children)
    printRegionDot(os, function, functionIndex, function.regions[childId],
                   includeCarried);
  os << "  }\n";
}

void printFunctionDot(llvm::raw_ostream &os, const FunctionDAG &function,
                      uint32_t functionIndex, bool includeCarried) {
  os << "  subgraph cluster_f" << functionIndex << " {\n";
  os << "    label=\"function: " << dotEscape(function.name) << "\";\n";
  os << "    style=solid;\n";
  if (function.rootRegion < function.regions.size())
    printRegionDot(os, function, functionIndex,
                   function.regions[function.rootRegion], includeCarried);
  os << "  }\n";
}

} // namespace

mlir::LogicalResult
mlir::triton::pipelinedag::printJson(const PipelineDAG &dag,
                                     llvm::raw_ostream &stream) {
  {
    llvm::json::OStream os(stream, 2);
    os.object([&] {
      os.attribute("schema", JsonVal("triton-ascend.pipeline-dag"));
      os.attribute("version", 1);
      os.attribute("module", JsonVal(dag.moduleName));
      os.attributeArray("functions", [&] {
        for (const FunctionDAG &function : dag.functions)
          printFunction(os, function);
      });
    });
  }
  stream << "\n";
  return llvm::success();
}

mlir::LogicalResult
mlir::triton::pipelinedag::printDot(const PipelineDAG &dag,
                                    llvm::raw_ostream &stream,
                                    bool includeCarried) {
  stream << "digraph pipeline_dag {\n";
  stream << "  graph [fontname=\"monospace\", rankdir=LR, compound=true];\n";
  stream << "  node [fontname=\"monospace\"];\n";
  stream << "  edge [fontname=\"monospace\"];\n";
  stream << "  subgraph cluster_legend {\n";
  stream << "    label=\"legend\";\n";
  stream << "    legend [shape=plaintext, label=\"box: instruction / diamond: "
            "structural / ellipse: pipe proxy\\nblack: SSA / red: RAW / blue: "
            "WAR / orange: WAW / gray: pipe order\"];\n";
  stream << "  }\n";
  for (size_t i = 0; i < dag.functions.size(); ++i)
    printFunctionDot(stream, dag.functions[i], static_cast<uint32_t>(i),
                     includeCarried);
  stream << "}\n";
  return llvm::success();
}
