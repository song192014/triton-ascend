# SMS 与 TileLang AutoSchedule 的 DAG 对照

> **代码基线**
> - SMS：`D:\Project\Triton\代码\flow\AscendNPU-IR`，`master`，HEAD `73f4ec4f5`
> - TileLang：`D:\Project\Triton\代码\flow\tilelang`，`main`，HEAD `a9748cff`，`VERSION 0.1.16`
>
> **整理日期**：2026-12-21
> **范围**：只对照“DAG 层”——节点、边、权重、资源、跨迭代、调度输出。
> 不展开两者的求解细节（SMS 的 swing 贪心、TileLang 的 Z3 编码）。

---

## 0. 一句话结论

| | SMS | TileLang AutoSchedule |
|---|---|---|
| 图形态 | **一张普通有向图** `(V, E)` | **一组带类型的关系约束**（不是单一图） |
| 节点 | Default WorkItem（计算）+ 合成 transfer | TaskNode / ControlNode（按 pipe 切） |
| 边 | 只有数据依赖 | 8 类关系，含 distance、可选方向、无序互斥 |
| 资源 | **完全不在图里**，由 MRT + ResMII 管 | 部分在约束里（无序 pair、容量和） |
| 跨迭代 | **不支持**，遇到就回退 | 支持，`distance = 0 / ≥1 / -1` |
| 输出 | `nodeToCycle` + `nodeToStage` | `k/r/b` + stage + buffer 版本 |

一句话：**SMS 是“纯图 + 旁路资源表”，TileLang 是“图 + 约束系统”。**

---

## 1. SMS 的 DAG

### 1.1 三层图

`MsDagBuilder.h:17-38` 写得很清楚：

```text
DAG1  每个 Default WorkItem 一个 compute 节点
      节点：ops、core、shape/dtype 元数据、WorkItem 粒度依赖
DAG2  合成 transfer 节点（可独立调度）
      由 DAG1 的数据边按 CVpie 存储迁移规则派生：
      mte2 GM→L1/UB、mte3 UB→L1/GM、mte1 L1→L0A/L0B、fixpipe L0C→...
DAG3  不可调度 data 节点（shape/dtype/bytes/storage/producer/consumers）
      只用于校验和内存规划
```

关键事实：

- **DAG1 的节点不是单条指令，是一个 WorkItem**（`MsDagBuilder.cpp:660-761`）；
- **DAG2 只在图上加节点和边，不改 WorkItem 归属**
  （`MsDagBuilder.h:30-34`：builder never creates/splits/merges/re-owns WorkItems）；
- **DAG3 不进 DDG**，只做旁路元数据（`MsDagBuilder.h:173-193`）。

### 1.2 节点

调度器只认 `OpNode`（`Alg/Sms/OpNode.h:23-30`）：

```cpp
struct OpNode {
  int ordinal;
  std::string name;
  std::string pipeline;     // cube/vector/vector1/vector2/mte1/mte2/mte3/fixpipe
  int latency = 1;
  int issueTime = 1;        // 占 MRT 槽位的时间
  bool isParallelUnit = false;
};
```

IR 侧的元数据在 `MsNode`（`MsDagBuilder.h:80-156`）：

```cpp
struct MsNode {
  int ddgIndex;
  MsNodeKind kind;          // CubeCompute / VectorGroup / Transfer
  Operation *primaryOp;     // VectorGroup 取组内第一个 op
  SmallVector<Operation*> ops;
  std::string pipeline;
  bool isParallelUnit;
  WorkItem *workItem;
  int workItemIndex;
  SmallVector<OperandInfo> operandInfos;   // shape/dtype/A/B slot
  bool isSynthetic;
  std::string storageTag;   // GM_to_L1 / L1_to_L0A / L0C_to_UB ...
  int sourceComputeIdx;
  int targetComputeIdx;
  int cubeOperandSlot;
};
```

三类节点（`MsDagBuilder.h:70-77`）：

| Kind | 含义 | 建点位置 |
|---|---|---|
| `CubeCompute` | 一个 cube 计算 op（如 `hivm.hir.mmad_l1`） | DAG1，每个 WorkItem 一个 |
| `VectorGroup` | 一组不可分的 vector 计算 op | DAG1，按 WorkItem |
| `Transfer` | MTE1/MTE2/MTE3/fixpipe | DAG2，合成 |

### 1.3 边

只有一种边：`DDGEdge`（`Alg/Sms/DDG.h:24-28`）

```cpp
struct DDGEdge {
  int src;
  int dst;
  int latency;   // = nodes[src].latency
};
```

`addEdge` 在创建时拷贝源节点 latency（`DDG.cpp:36-44`），
之后 latency 被重写时靠 `refreshEdgeLatencies()` 同步（`DDG.cpp:46-56`）。

边的来源（`MsDagBuilder.cpp`）：

| 来源 | 位置 | 规则 |
|---|---|---|
| SSA 数据依赖 | `:763-830` | 只看 DPS **输入** operand，沿 view/cast/to_tensor 找根 producer |
| separator 依赖 | `:832-880` | Fixpipe/Store/跨核 Copy 等，沿 shaped result 向前 DFS |
| DAG2 transfer 链 | `:1035-1365` | 把 compute→compute 边替换成 `compute → mte2 → mte1 → compute` 等链 |

注意：**DDG 里没有距离、没有 stage、没有资源边、没有 buffer 边。**

### 1.4 资源：不在图里

资源冲突由 `MRT`（模预约表）单独管（`Alg/Sms/MRT.h:26-39`）：

```cpp
class MRT {
  int ii;
  std::map<std::string, std::vector<int>> slots;
  std::map<std::string, std::vector<std::tuple<int,int,int>>> parallelLog;
public:
  bool isParallel(const std::string &pipeline) const;
  bool isIntervalFree(int cycle, const std::string &pipeline, int duration) const;
  void reserve(int cycle, const std::string &pipeline, int nodeIdx, int duration);
  void rebuild(int newII, const std::map<int,int> &scheduled, const DDG &ddg);
};
```

- 单占位单元：`cube / vector / vector1 / vector2`
- 并行单元：`mte1 / mte2 / mte3 / fixpipe`
- `ResMII` 只统计单占位单元（`ResMII.cpp:26-38`）：

```cpp
static const std::set<std::string> singleUnits{"cube","vector","vector1","vector2"};
```

- `II` 从 `ResMII` 起线性试，最多 20 次（`SmsScheduler.cpp:152-180`）。

**结论：SMS 的 DAG 只表达“谁必须在谁之后”，不表达“谁和谁抢资源”。**

### 1.5 权重

`latency` 和 `issueTime` 两个字段，来源有三：

1. DAG1 建点时取 WorkItem 内 core op 的 max（`MsDagBuilder.cpp:726-745`）；
2. DAG2 transfer 先置 1（`:1081-1082`）；
3. 代价模型回填（`assignCosts`，`:1607-1720`）：

```cpp
ddgNode.latency   = static_cast<int>(cost.costTime);
ddgNode.issueTime = static_cast<int>(cost.costTime);
```

注意：**`costTime` 单位是 ns，但直接当 cycles 用，没有换算**。

### 1.6 跨迭代：直接拒绝

`buildWorkItemDependencies` 检测 iter_arg 的生产者/消费者是否属于不同 WorkItem
（`MsDagBuilder.cpp:886-922`）：

```cpp
if (!sharesOwner) {
  result.hasLoopCarriedDeps = true;
  result.loopCarriedDiag = "cross-WorkItem loop-carried recurrence on iter_arg #" + ...;
  return pipelineLoop->emitWarning("[ms-dag-builder] cross-WorkItem loop-carried recurrence ...");
}
```

头文件也写明（`MsDagBuilder.h:30-34`、`:239-244`）：

- 同一个 WorkItem 内的 recurrence 合法，不进 DDG；
- 跨 WorkItem 的 recurrence **无 RecMII 支持**，整次构建失败，回退 Default。

### 1.7 调度输出与分区

`ScheduleResult`（`SmsScheduler.h:24-30`）：

```cpp
struct ScheduleResult {
  int ii;
  std::map<int,int> nodeToCycle;
  std::map<int,int> nodeToStage;
  int stageCount;
};
```

- `stage = cycle / ii`（`SmsScheduler.cpp:137-142`）；
- `MsPartitioner` 再把“节点→stage”落成“WorkItem→preload 坐标”
  （`MsPartitioner.cpp:143-166`）：

```cpp
int64_t depth = maxStage - minStage + 1;
slot.preloadCoordinate = pipelineDepth - 1 - stage;
```

即 **DAG → schedule（标签）→ DAG 变换（按 stage 分 WorkItem）→ IR**。

### 1.8 校验

`verifyDag`（`DagVerifier.cpp:26-50`）：

- pipeline 必须在合法集合；
- `latency > 0`、`issueTime > 0`；
- 拓扑序必须覆盖全部节点（**有环直接失败**）。

---

## 2. TileLang 的 DAG

### 2.1 先说清楚：它不是一张图

TileLang 没有 `DDG` 这种结构。它把依赖拆成**多组带类型的关系**，
一起喂给 Z3（`auto_schedule.cc` → `z3_scheduler.py`）。

所以严格说，它的“DAG”是：

```text
节点集合 + 8 类关系
  有向：data、pipe_order、stage_order、register_phase
  无序：resource、owner_exclusion
  隐式：var（Let）依赖、special register 依赖
```

### 2.2 节点

`IRStructure`（`ir_structure.h:247-371`），两种 Kind（`:249`）：

```cpp
enum class Kind { kTask, kControl };
```

| 类型 | 含义 | 关键字段 |
|---|---|---|
| `TaskNode`（`:494`） | 一个叶子任务 | `stmt`、`outer_ctx`、`pipe_mask_`、`hbm_mask_`、`read/write_regions_`、`read/write_vars_`、`special_write_mask_` |
| `ControlNode`（`:688`） | 一个控制结构（循环/条件） | `children`、`control`（ForNode 等）、`GetPipeMask()` 取子节点并集 |

节点粒度：**按 pipe 切出来的 task**，不是单条指令，也不是整个 WorkItem。

每个节点带的资源信息：

- `GetPipeMask()`：MTE1/MTE2/MTE3/Cube/Vector/Fixpipe/Scalar 位掩码；
- `GetHbmMask()`：HBM 端口；
- `GetSpecialWriteMask()` / `GetSpecialReadMask()`：特殊寄存器；
- `GetReadRegions()` / `GetWriteRegions()`：`BufferRegion`；
- `outer_ctx`：该 task 构建时的约束环境（循环范围、guard、assume）。

### 2.3 八类关系

#### (1) buffer 数据依赖 `kData`

`DependencyKind`（`dependency_analysis.h:46-56`）：

```cpp
enum class DependencyKind {
  kData,
  kOwnerExclusion,
};
```

`DepInfo`（`dependency_analysis.h:56-68`）：

```cpp
struct DepInfo {
  IRStructure *prod_node;
  IRStructure *cons_node;
  Optional<Var> storage;
  std::vector<DependencyTaskPair> task_pairs;
  int distance;   // 0 同迭代；-1 未解析跨迭代；>=1 手动多 buffer 的物理距离
  DependencyKind kind;
};
```

转成 Z3 输入（`auto_schedule.cc:1187-1235`）：

```cpp
if (dep.kind == kOwnerExclusion) {
  owner_exclusion_deps.emplace_back(i, j, latency, reverse_latency);
} else if (dep.distance >= 0) {
  data_deps.emplace_back(i, j, dep.distance, latency);
} else {
  // -1 → 编码 storage version id 成负 distance，交给 Z3 的 buf_i
  distance = -(int64_t)it->second - 1;
  data_deps.emplace_back(i, j, distance, latency);
}
```

Z3 侧（`z3_scheduler.py:479-486`）：

```cpp
// 正 distance
solver.add(start_vars[v] - start_vars[u] >= latency - ii_mid * distance);
// 负 distance → 版本变量
solver.add(start_vars[v] - start_vars[u] >= latency - ii_mid * buffer_vars[buffer_var_id]);
```

#### (2) owner 互斥 `kOwnerExclusion`

两个 disjoint owner 共用一条物理环（`dependency_analysis.h:48-54`）。
方向可选，两个方向各有一个 latency（`auto_schedule.cc:1197-1206`）：

```cpp
owner_exclusion_deps.emplace_back(i, j, latency, reverse_latency);
```

Z3 侧（`z3_scheduler.py:513-522`）：

```cpp
i_before_j = z3.Bool(f"Owner_{i}_{j}");
solver.add(z3.Implies(i_before_j, r_vars[j] - r_vars[i] >= latency_i_j));
solver.add(z3.Implies(i_before_j, r_vars[i] - r_vars[j] + ii_mid >= latency_j_i));
solver.add(z3.Implies(z3.Not(i_before_j), r_vars[i] - r_vars[j] >= latency_j_i));
solver.add(z3.Implies(z3.Not(i_before_j), r_vars[j] - r_vars[i] + ii_mid >= latency_i_j));
```

#### (3) 资源互斥 `resource_deps`（无序）

`HasResourceDependency`（`auto_schedule.cc:330-340`）：

```cpp
if ((NodeResourceMask(a) & NodeResourceMask(b) & core_pipes) != 0) return true;
return (a->GetHbmMask() & b->GetHbmMask()) != 0;
```

收集时排除 Scalar（`auto_schedule.cc:1233-1235`）：

```cpp
if (HasResourceDependency(nodes[i], nodes[j],
                          ~((uint16_t)ResourcePipe::kScalar)))
  resource_deps.emplace_back(i, j);
```

Z3 侧（`z3_scheduler.py:497-509`）：同资源 pair 加 `O_ij` 布尔顺序，
两条 Implies 各含一个 `+ii_mid` 回绕项。

#### (4) 同 pipe 源序 `pipe_order_deps`

只在 manual schedule 下生成（`auto_schedule.cc:1236-1239`）：

```cpp
if (manual_schedule && (NodeResourceMask(nodes[i]) & NodeResourceMask(nodes[j])) != 0)
  pipe_order_deps.emplace_back(i, j);
```

Z3 侧（`z3_scheduler.py:450-456`）：

```cpp
solver.add(r_vars[previous] + gap <= r_vars[current]);
```

#### (5) 阶段顺序 `stage_order_deps`

两类来源：

- 复制 Let 变量时要求 `k_u <= k_w`（`auto_schedule.cc:1265` 附近）；
- `write_counter` 的 storage 两侧都加（`auto_schedule.cc:1245-1260`）：

```cpp
data_deps.emplace_back(i, j, 0, 0);
stage_order_deps.emplace_back(i, j);
stage_order_deps.emplace_back(j, i);
```

#### (6) 特殊寄存器相位 `register_phase_deps`

配置寄存器（HF32/MMAD direction/pad/atomic）的写读顺序（`auto_schedule.cc:1130-1186`）：

```cpp
add_register_dep(u, v, wrap, latency, overlap);
```

Z3 侧（`z3_scheduler.py:476-477`）：

```cpp
solver.add(r_vars[v] + wrap * ii_mid >= r_vars[u] + gap);
```

#### (7) Let 变量依赖

`HasVarDependency`（`auto_schedule.cc:320-328`），写成 `distance = 0` 的 data 边：

```cpp
data_deps.emplace_back(i, j, 0, latencies[i]);
```

#### (8) 特殊寄存器普通依赖

`special_write_mask` 与对方读掩码重叠时，按 i<j 决定 wrap（`auto_schedule.cc:1150-1185`）：

- `i < j`：`(i→j, wrap=0)` + `(j→i, wrap=1)`；
- `i > j`：`(i→j, wrap=1)` + `(j→i, wrap=0)`。

### 2.4 权重

- `latency`：`EstimateLatency` 的 `TaskCostEstimator`（`estimate_latency.cc:268-330`），
  输出 `latency`、`ii`；
- `ii`：来自 `T.Task(ii=...)` 注解，或估算（`schedule_hint.py:65-115`）；
- Z3 用 `latencies[i]` 和 `iis[i]` 两个数组（`z3_scheduler.py:276-300`）。

### 2.5 调度输出

`z3_schedule_loop_python` 返回（`z3_scheduler.py:276-300`）：

```text
start_times     : 每个 task 的 S = k*II + r
buffer_versions : 每个 storage 的 V
minimal_II      : 最小可行 II
```

C++ 侧（`auto_schedule.cc:1403-1415`）：

```cpp
int k = start_times[i] / ii;      // stage
// phys_time = start_time - stage * ii
```

之后：

- `PrepareMultiBuffer` 把 V 落成 owner/mode/counter；
- `MaterializeMultiBuffer` 把 buffer 变成 `[V, ...]`；
- `InsertSync` 按 `epoch % V` 分配 flag id。

### 2.6 层级

TileLang 的调度是**递归的**：

- `ScheduleRecursive` 递归进 ControlNode；
- `ScheduleList` 调度一个有序 child list；
- `Z3SchedulePythonLoop` 专门调度循环体（带 distance）。

（`auto_schedule.cc:137-165`，`ScheduleBuilder` 声明）

所以它的图不是全局一张，而是**每个 child list 一张局部图**。

---

## 3. 对照表

| 维度 | SMS | TileLang AutoSchedule |
|---|---|---|
| 图的形态 | 单张 `DDG{V,E}` | 节点 + 8 类关系（约束系统） |
| 节点粒度 | Default WorkItem（计算）；DAG2 合成 transfer | TaskNode（按 pipe 切的 task）；ControlNode（控制结构） |
| 节点字段 | `pipeline/latency/issueTime/isParallelUnit` | `pipe_mask/hbm_mask/read-write regions/vars/special regs/outer_ctx` |
| 边类型 | 仅数据依赖 | data / owner-exclusion / resource / pipe-order / stage-order / register-phase / var / special-reg |
| 边带距离 | 否 | 是（`distance = 0 / ≥1 / -1`） |
| 资源冲突 | 图外（MRT） | 图内（无序 pair + 容量和） |
| buffer 容量 | 不建模 | `Σ b*size <= cap`（`z3_scheduler.py:469`） |
| 跨迭代 | 不支持，直接回退 | 支持（distance / owner ring） |
| 权重来源 | WorkItem max → cost model | EstimateLatency → `T.Task` 覆盖 |
| II 求法 | ResMII 起线性试 20 次 | 二分（`z3_scheduler.py:425`） |
| 输出 | `nodeToCycle/nodeToStage` | `k/r/b` + stage + versions |
| 图变换 | `MsPartitioner` 按 stage 切 WorkItem | `MaterializeMultiBuffer` 加版本维 |
| 失败行为 | 回退 Default | 退化为串行（`z3_scheduler.py:565-580`） |
| 环检测 | `verifyDag` 拓扑序 | Z3 无解即失败 |

---

## 4. 对“以操作为节点 + 依据依赖调度”的启示

你现在的选择是“以操作为节点，在 pipe 间和 pipe 内切块”。从两份参考里可以直接拿走三点：

### 4.1 pipe 间的“切块”可以学 SMS 的 DAG2

SMS 不直接在 compute 节点之间调度，而是**插入合成 transfer 节点**，
把 `compute → compute` 的一条边变成：

```text
compute → mte2(GM→L1) → mte1(L1→L0A/B) → compute
compute → fixpipe(L0C→UB) → vector
vector → mte3(UB→L1) → mte1(L1→L0A/B) → cube
```

（`MsDagBuilder.cpp:1035-1365`）

这样“pipe 间切块”就有了显式的节点和边，而不是靠隐式规则。
如果你要按操作建图，这一层是现成的模板。

### 4.2 buffer 复用可以学 TileLang 的“负 distance / owner exclusion”

- 需要版本数作为变量：用负 distance 编码（`z3_scheduler.py:481-486`）；
- 两个 owner 共用一条物理环：用无序 + 双向回绕（`:513-522`）。

这两招的共同点是：**把“资源”变成“方向可选的边”**，
既保留了图的形式，又把选择权交给求解器。

### 4.3 资源可以后置，但接口要留全

SMS 证明了：**资源完全可以不进图**，只要节点带 `pipeline` 和 `issueTime`，
调度器用 MRT 旁路检查即可。

如果你打算“资源/buffer 进底层前再补”，那节点至少要带：

```text
pipe, latency, issueTime
read_regions, write_regions
core
```

否则底层补充时既无法判断互斥，也无法插入正确的同步。

### 4.4 一个直接可用的取舍

| 你的需求 | 建议参考 |
|---|---|
| pipe 间显式切块 | SMS DAG2 的合成 transfer 节点 |
| pipe 内顺序 | SMS 的 `pipeline` + TileLang 的 `pipe_order_deps` |
| 跨迭代 | TileLang 的 `distance` |
| buffer 复用 | TileLang 的负 distance / owner exclusion |
| 资源后置 | SMS 的 MRT 思路（图外检查） |
| 失败退路 | SMS 回退 Default；TileLang 退化串行 |

---

## 5. 行号索引

### 5.1 SMS

| 内容 | 文件 | 行 |
|---|---|---|
| DAG1/2/3 设计说明 | `MsDagBuilder.h` | 17-38 |
| `MsNodeKind` | 同上 | 70-77 |
| `MsNode` | 同上 | 80-156 |
| `MsDataNode` / `MsStorage` | 同上 | 163-193 |
| `MsDagBuildResult` | 同上 | 217-266 |
| `OpNode` | `Alg/Sms/OpNode.h` | 23-30 |
| `DDGEdge` / `DDG` | `Alg/Sms/DDG.h` | 24-54 |
| `addEdge` / `refreshEdgeLatencies` | `Alg/Sms/DDG.cpp` | 36-56 |
| DAG1 建点 | `MsDagBuilder.cpp` | 660-761 |
| DAG1 建边 + 跨迭代拒绝 | 同上 | 763-922 |
| DAG2 transfer | 同上 | 1035-1365 |
| DAG3 data 节点 | 同上 | 1372-1605 |
| 代价回填 | 同上 | 1607-1720 |
| `MRT` | `Alg/Sms/MRT.h` | 26-39 |
| `ResMII` | `Alg/Sms/ResMII.cpp` | 26-38 |
| `placeNode` / `trySchedule` | `Alg/Sms/SmsScheduler.cpp` | 35-150 |
| `smsSchedule` | 同上 | 152-180 |
| `verifyDag` | `Alg/Sms/DagVerifier.cpp` | 26-50 |
| `preloadCoordinate` | `MsPartitioner.cpp` | 143-166 |

### 5.2 TileLang

| 内容 | 文件 | 行 |
|---|---|---|
| `IRStructure` / `Kind` | `ir_structure.h` | 247-371 |
| `TaskNode` | 同上 | 494-560 |
| `ControlNode` | 同上 | 688-720 |
| `DependencyKind` / `DepInfo` | `dependency_analysis.h` | 46-68 |
| `AnalyzeDependencies` | `dependency_analysis.cc` | 261 |
| 资源依赖判定 | `auto_schedule.cc` | 330-340 |
| Var 依赖 | 同上 | 320-328 |
| Let / 特殊寄存器依赖 | 同上 | 1108-1186 |
| 依赖转 Z3 输入 | 同上 | 1187-1235 |
| 资源/pipe 顺序收集 | 同上 | 1233-1265 |
| Z3 循环求解器 | `z3_scheduler.py` | 276-660 |
| 数据依赖 | 同上 | 479-486 |
| 资源顺序 | 同上 | 497-509 |
| owner 互斥 | 同上 | 513-522 |
| 容量约束 | 同上 | 469 |
| 退化串行 | 同上 | 565-580 |
| stage 恢复 | `auto_schedule.cc` | 1403-1415 |
| 版本物化 | `materialize_multi_buffer.cc` | 99, 252-265, 534 |
| 同步 ID | `insert_sync.cc` | 3087-3096 |

---

## 6. 归档

本文同时归档到个人仓：

- repo：`https://github.com/song192014/load-mask`
- branch：`load_mask_files`
- path：`docs/dag_sms_vs_tilelang.md`

（归档文件内容与本文一致。）
