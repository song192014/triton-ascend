#!/usr/bin/env python3
"""Convert ``[pipeline-dag]`` text output to a Mermaid flowchart.

Usage:
    triton-opt ... --pipeline-dag-analysis='print-dag=true' -o /dev/null \
        2>&1 | python3 pipeline_dag_to_mermaid.py -o graph.mmd

    python3 pipeline_dag_to_mermaid.py dump.txt --direction TB --with-glue

The input is the human-readable listing produced by ``printText`` in
DAGPrinter.cpp.  Unknown lines are ignored so old/new dumps remain readable.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from typing import Optional

PREFIX = "[pipeline-dag]"


@dataclass
class Node:
    id: int
    kind: str
    op: str
    pipe: str = ""
    pipes: str = ""
    owner: Optional[int] = None
    seq: int = 0
    loc: str = ""
    support: list[int] = field(default_factory=list)
    pinned: list[int] = field(default_factory=list)


@dataclass
class Edge:
    src: int
    dst: int
    kind: str
    strength: str = "must"
    carried: bool = False
    distance: str = ""


@dataclass
class Glue:
    id: int
    op: str
    seq: int = 0
    owner: Optional[int] = None
    loc: str = ""


@dataclass
class Region:
    id: int
    kind: str
    parent: Optional[int] = None
    owner: Optional[int] = None
    loop: str = ""
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    glue: list[Glue] = field(default_factory=list)


@dataclass
class Function:
    name: str
    regions: dict[int, Region] = field(default_factory=dict)


def _strip_prefix(line: str) -> str:
    line = line.rstrip("\n")
    if line.startswith(PREFIX):
        line = line[len(PREFIX):]
    return line.strip()


def _parse_ids(text: str) -> list[int]:
    match = re.search(r"\[([^\]]*)\]", text)
    if not match or not match.group(1).strip():
        return []
    return [int(item) for item in re.findall(r"#(\d+)", match.group(1))]


def _parse_loc(text: str) -> str:
    match = re.search(r"loc=(.*?)(?=\s+(?:support|pinned)=\[|$)", text)
    return match.group(1).strip() if match else ""


def _parse_node(rest: str, node_id: int, kind: str, op: str) -> Node:
    node = Node(id=node_id, kind=kind, op=op)
    if kind == "instruction":
        match = re.search(r"pipe=(\w+)", rest)
        if match:
            node.pipe = match.group(1)
    elif kind == "structural":
        match = re.search(r"pipes=([\w,]+)", rest)
        if match:
            node.pipes = match.group(1)
    elif kind == "pipe_proxy":
        match = re.search(r"owner=#(\d+)", rest)
        if match:
            node.owner = int(match.group(1))
        match = re.search(r"pipe=(\w+)", rest)
        if match:
            node.pipe = match.group(1)
    match = re.search(r"seq=(\d+)", rest)
    if match:
        node.seq = int(match.group(1))
    node.loc = _parse_loc(rest)
    node.support = _parse_ids(rest) if "support=[" in rest else []
    node.pinned = _parse_ids(rest) if "pinned=[" in rest else []
    return node


def parse(text: str) -> tuple[str, list[Function]]:
    module = ""
    functions: list[Function] = []
    function: Optional[Function] = None
    region: Optional[Region] = None

    for raw in text.splitlines():
        line = _strip_prefix(raw)
        if not line:
            continue

        match = re.match(r"module=(\S*)", line)
        if match:
            module = match.group(1)
            continue

        match = re.match(r"function @(\S+)\s+regions=\d+\s+nodes=\d+", line)
        if match:
            function = Function(name=match.group(1))
            functions.append(function)
            region = None
            continue

        match = re.match(r"region #(\d+) kind=(\S+)(.*)", line)
        if match and function is not None:
            region = Region(id=int(match.group(1)), kind=match.group(2))
            rest = match.group(3)
            parent = re.search(r"parent=#(\d+)", rest)
            owner = re.search(r"owner=#(\d+)", rest)
            loop = re.search(r"loop=(.*)$", rest)
            if parent:
                region.parent = int(parent.group(1))
            if owner:
                region.owner = int(owner.group(1))
            if loop:
                region.loop = loop.group(1).strip()
            function.regions[region.id] = region
            continue

        match = re.match(r"node #(\d+) kind=(\S+) op=(\S+)(.*)", line)
        if match and region is not None:
            region.nodes.append(
                _parse_node(match.group(4), int(match.group(1)),
                            match.group(2), match.group(3)))
            continue

        match = re.match(
            r"edge #(\d+) -> #(\d+) kind=(\S+) strength=(\S+)", line)
        if match and region is not None:
            region.edges.append(Edge(
                src=int(match.group(1)), dst=int(match.group(2)),
                kind=match.group(3), strength=match.group(4)))
            continue

        match = re.match(
            r"carried #(\d+) -> #(\d+) kind=(\S+) strength=(\S+)"
            r"(?:\s+distance=(\S+))?", line)
        if match and region is not None:
            region.edges.append(Edge(
                src=int(match.group(1)), dst=int(match.group(2)),
                kind=match.group(3), strength=match.group(4), carried=True,
                distance=match.group(5) or ""))
            continue

        match = re.match(r"glue #(\d+) op=(\S+) seq=(\d+)(.*)", line)
        if match and region is not None:
            rest = match.group(4)
            owner = re.search(r"owner=#(\d+)", rest)
            region.glue.append(Glue(
                id=int(match.group(1)), op=match.group(2),
                seq=int(match.group(3)),
                owner=int(owner.group(1)) if owner else None,
                loc=_parse_loc(rest)))
            continue

    return module, functions


def _escape_label(text: str) -> str:
    return (text.replace("&", "&amp;").replace('"', "&quot;")
            .replace("|", "/").replace("\n", " "))


def _node_ref(function_index: int, node_id: int) -> str:
    return f"n{function_index}_{node_id}"


def _node_line(function_index: int, node: Node, with_loc: bool) -> str:
    ref = _node_ref(function_index, node.id)
    label = f"#{node.id} {node.op}"
    if node.kind == "instruction":
        label += f"<br/>pipe={node.pipe}"
    elif node.kind == "structural":
        label += f"<br/>pipes={node.pipes}"
    elif node.kind == "pipe_proxy":
        label += f"<br/>owner=#{node.owner} pipe={node.pipe}"
    if node.seq:
        label += f"<br/>seq={node.seq}"
    if with_loc and node.loc:
        label += f"<br/>{node.loc}"
    label = _escape_label(label)
    if node.kind == "instruction":
        pipe_class = re.sub(r"\W", "_", node.pipe or "unknown")
        return f'{ref}["{label}"]:::pipe_{pipe_class}'
    if node.kind == "structural":
        return f'{ref}{{"{label}"}}:::structural'
    return f'{ref}(["{label}"]):::proxy'


EDGE_LABELS = {
    "ssa": "SSA",
    "memory_raw": "RAW",
    "memory_war": "WAR",
    "memory_waw": "WAW",
    "pipe_order": "P",
}


def _edge_line(function_index: int, edge: Edge) -> str:
    label = EDGE_LABELS.get(edge.kind, edge.kind.upper())
    if edge.carried:
        label += f" d={edge.distance or '?'}"
    if edge.strength == "may":
        label += " (may)"
    label = _escape_label(label)
    if edge.carried or edge.kind in ("memory_war", "memory_waw",
                                     "pipe_order"):
        arrow = "-.->"
    else:
        arrow = "-->"
    return (f"{_node_ref(function_index, edge.src)} {arrow}|{label}| "
            f"{_node_ref(function_index, edge.dst)}")


def _region_label(region: Region) -> str:
    label = f"region #{region.id} {region.kind}"
    if region.owner is not None:
        label += f" owner=#{region.owner}"
    if region.loop:
        label += f"<br/>loop={region.loop}"
    return _escape_label(label)


def to_mermaid(module: str, functions: list[Function], direction: str,
               with_glue: bool, with_loc: bool) -> str:
    lines = ["%% generated from pipeline-dag text",
             "%% solid: SSA/RAW; dotted: WAR/WAW/PipeOrder/carried"]
    if module:
        lines.append(f"%% module={module}")
    lines.append(f"flowchart {direction}")

    for function_index, function in enumerate(functions):
        lines.append(
            f'  subgraph F{function_index}["function @'
            f'{_escape_label(function.name)}"]')

        children: dict[int, list[int]] = {rid: [] for rid in function.regions}
        roots: list[int] = []
        for rid, region in function.regions.items():
            if region.parent is not None and region.parent in function.regions:
                children[region.parent].append(rid)
            else:
                roots.append(rid)

        def emit_region(region_id: int, indent: str) -> None:
            region = function.regions[region_id]
            lines.append(
                f'{indent}subgraph R{function_index}_{region_id}'
                f'["{_region_label(region)}"]')
            for node in region.nodes:
                lines.append(
                    f"{indent}  {_node_line(function_index, node, with_loc)}")
            if with_glue:
                for entry in region.glue:
                    owner = "pinned" if entry.owner is None else \
                        f"owner=#{entry.owner}"
                    lines.append(
                        f"{indent}  %% glue #{entry.id} op={entry.op} "
                        f"seq={entry.seq} {owner}")
            for child in children[region_id]:
                emit_region(child, indent + "  ")
            lines.append(f"{indent}end")

        for root in roots:
            emit_region(root, "    ")

        for region in function.regions.values():
            for edge in region.edges:
                lines.append(
                    f"    {_edge_line(function_index, edge)}")
        lines.append("  end")

    lines.extend([
        "  classDef pipe_cube fill:#dce8ff,stroke:#333;",
        "  classDef pipe_vector fill:#ffe8dc,stroke:#333;",
        "  classDef pipe_mte2 fill:#fff5d6,stroke:#333;",
        "  classDef pipe_mte3 fill:#f3e4ff,stroke:#333;",
        "  classDef pipe_mte1 fill:#e6f7ec,stroke:#333;",
        "  classDef pipe_fixpipe fill:#e8f5e9,stroke:#333;",
        "  classDef pipe_scalar fill:#f5f5f5,stroke:#333;",
        "  classDef pipe_unknown fill:#ffffff,stroke:#333;",
        "  classDef structural fill:#fff2cc,stroke:#b8860b;",
        "  classDef proxy fill:#f0f0f0,stroke:#666,"
        "stroke-dasharray:3 3;",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert pipeline-dag text output to Mermaid.")
    parser.add_argument("input", nargs="?", default="-",
                        help="input text file, or - for stdin")
    parser.add_argument("-o", "--output", default="-",
                        help="output .mmd file, or - for stdout")
    parser.add_argument("--direction", default="LR",
                        choices=["LR", "RL", "TB", "BT"])
    parser.add_argument("--with-glue", action="store_true",
                        help="emit glue entries as Mermaid comments")
    parser.add_argument("--with-loc", action="store_true",
                        help="include source locations in node labels")
    args = parser.parse_args()

    text = sys.stdin.read() if args.input == "-" else \
        open(args.input, encoding="utf-8").read()
    module, functions = parse(text)
    mermaid = to_mermaid(module, functions, args.direction,
                         args.with_glue, args.with_loc)

    if args.output == "-":
        sys.stdout.write(mermaid)
    else:
        with open(args.output, "w", encoding="utf-8") as stream:
            stream.write(mermaid)


if __name__ == "__main__":
    main()
