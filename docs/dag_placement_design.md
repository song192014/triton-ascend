# 流水排布 DAG 的放置位置与边界

> **性质**：设计备忘（针对“DAG 放在哪个 pass、放在 pipeline 前还是内”的问题）
> **整理日期**：2026-12-23
> **代码基线**
> - triton-ascend：`flow-outer-event-loop` @ `3b73949b0`（Dynamic CV Pipeline 源码）
> - AscendNPU-IR：`master` @ `73f4ec4f5`（HIVM CVPipelining / SMS）
> - tilelang：`main` @ `a9748cff`（作为“DAG = analysis”的参考实现）

---

## 0. 结论（TL;DR）

1. **DAG 应该是一个只读分析结果（analysis），不是“在 pipeline 之前先把 IR 依次排好”的改写 pass。**
2. 两条线**现在都已经有 DAG**，问题不是“要不要建”，而是“统一 schema、放在哪一层建”：
   - 静态 native CVP：`WorklistBuilder` + SMS `MsDagBuilder`，在 `CVPipelining` pass 内部；
   - 动态 CV Pipeline：`DataDependencyAnalysisPass`，在 `SplitDataflow` 内部、跨核搬运和同步插入之前。
3. **推荐落点**：
   - HIVM 静态线：`MarkMultiBuffer` 之后、`CVPipelining` 之前（或 `CVPipelining` 入口）；
   - TA 动态线：沿用 `SplitDataflow` 的 Step 2（`AddBlockIdForControlOps` 之后、`InterCoreTransferAndSync` 之前）；
   - 自研排布器：DAG 放在自己 pass 的入口，复用构建库而不复用实例。
4. **“pipeline 之前先依次排布”只能作为失败兜底（fallback baseline）**，不能作为主路径：提前线性化会丢掉跨迭代 distance 和 II 选择空间，并且会让 pipeline 自己的依赖/同步分析失效。

一句话：**统一“DAG 的数据模型和构建库”，不统一“一个全局 DAG pass 实例”。**

---

## 1. 先分清三件事

讨论“DAG 放哪”之前，必须把下面三件事拆开，否则结论会互相打架：

| 事情 | 含义 | 是否应该提前到 pipeline 之前 |
|---|---|---|
| 建 DAG | 从 IR 里读出节点和依赖边（只读） | 可以，但必须在依赖事实稳定之后 |
| 定顺序 | 按 DAG 给节点一个拓扑序/优先级 | 可以，但只作为提示或兜底 |
| 改写 IR | 按顺序真正重排语句、插同步、分 stage | **不行**，这是 pipeline 的职责 |

同事的提议把“建 DAG + 依次排布”当成一个前置 pass，风险主要出在第三列：如果前置 pass 真的重排了 IR，后面的 pipeline 拿到的是一个已经被定死顺序的程序，跨迭代调度和 II 搜索的空间就没有了。

---

## 2. 现状：两条线各自的 DAG

### 2.1 静态 native CVP（AscendNPU-IR，HIVM 层）

`CVPipelining.cpp` 里先跑 Default `WorklistBuilder` 得到权威的 WorkItem 划分，SMS 模式再在其上建 DDG：

```text
CVPipelining.cpp:3279-3280
  // ---- Authoritative WorkItem partition (Default WorklistBuilder) ----
  // Always run the Default WorklistBuilder first.
CVPipelining.cpp:3307-3380
  schedulerMode == Sms
    → MsDagBuilder(defaultBuild) → sms::smsSchedule(dagResult->ddg)
    → MsPartitioner 把 stage 分区写回
```

也就是说，静态线的 DAG 是**调度 pass 内部的产物**，不是独立 pass；节点粒度是 WorkItem，边是数据依赖，资源通过 MRT/ResMII 旁路。

### 2.2 动态 CV Pipeline（triton-ascend，TA 侧）

`SplitDataflow` 的子 pass 顺序（`SplitDataflow.cpp:45-95`）：

```text
CheckUnsupportedScenario
AddBlockIdForControlOps          // 给控制流打 block_id
[ReorderOuterEventCarry]         // 仅 outer main loop
DataDependencyAnalysis           // ★ 依赖 DAG：v2c / c2v / c2c / memory
InterCoreTransferAndSync         // 消费 DAG，插跨核搬运与 PIPE_S 同步
MarkMainLoop
SeparateCVScope
PreserveControlAttrsCanonicalize
RefineArgsBlockId
```

`DataDependencyAnalysis` 已经输出多张依赖表（`DataDependencyAnalysis.h:105-126`）：

```cpp
v2cDependencies      // Vector → Cube
c2vDependencies      // Cube → Vector
c2cDependencies      // Cube → Cube
memoryDependencies   // 内存依赖
intraC2CDependencies // Cube 链内部依赖
```

所以动态线的“pipeline 前建依赖 DAG”**已经是既成事实**，而且位置就在 `InterCoreTransferAndSync` 之前。

### 2.3 参考：TileLang 把 DAG 当 analysis

TileLang 没有全局 DAG pass：`ScheduleBuilder` 在调度每个 child list 时按需重建依赖（`auto_schedule.cc:589-635`，`AnalyzeDependencies` 在 `dependency_analysis.cc:260+`）。这支持一个判断：**DAG 是调度时的分析结果，不需要提前物化成全局 pass。**

---

## 3. TA 侧（triton-ascend）候选位置

入口：`third_party/ascend/backend/compiler.py:593-624`，动态 pipeline 子 pass 在 `AddDynamicCVPipeline.cpp:78-90`。

| 位置 | 锚点 | 此时已有什么 | 判断 |
|---|---|---|---|
| P1 linalg 之后、dynamic pipeline 之前 | `compiler.py:608-624` | 有 linalg 循环，但无 block 划分、无事件循环规整 | 太早，边不可靠 |
| P2 `NormalizeOuterLoop` 后、`PlanComputeBlock` 前 | `AddDynamicCVPipeline.cpp:80-82` | 外层循环已合并成事件流 | 只能建“跨 task 事件级”DAG，节点仍是 op |
| P3 `PlanComputeBlock` 后、`SplitDataflow` 前 | `AddDynamicCVPipeline.cpp:83-85` | Cube/Vector block 已划分 | 可行，适合 block 级 DAG |
| **P4 `AddBlockIdForControlOps` 后、`InterCoreTransferAndSync` 前** | `SplitDataflow.cpp:56-63` | block_id 已打、tensor 数据流仍完整 | **最佳；现有 DAG 就在这里** |
| P5 `SplitDataflow` 之后 | `AddDynamicCVPipeline.cpp:86-90` | 跨核搬运和同步已插入 | 太晚，顺序已固化 |

> 共 5 个候选点，真正可用 1～2 个（P3/P4），其中 P4 是现状。

---

## 4. HIVM 侧（AscendNPU-IR）候选位置

入口：`bishengir/lib/Dialect/HIVM/Pipelines/HIVMPipelines.cpp`。

| 位置 | 锚点 | 此时已有什么 | 判断 |
|---|---|---|---|
| H1 `triton_to_hivm` 后、core 推断前 | 早于 `:228` | 有 HIVM op，但 core/缓冲未定 | 太早 |
| H2 `InferFuncCoreType` / `AutoBlockify` 后、`MarkMultiBuffer` 前 | `:228-257` | core 已知，多缓冲未标 | core 可用，buffer 版本不可用 |
| **H3 `MarkMultiBuffer` 后、`CVPipelining` 前** | `:257-278` | core、pipe、多缓冲锚点都已定，尚未调度 | **静态线最佳落点** |
| H4 `CVPipelining` 内部 | `:278`，`CVPipelining.cpp:3279+` | 同上，且可复用 WorklistBuilder | **现状，最省事** |
| H5 `PartitionAndBindSubBlock` / `PlanMemory` 后 | `:284`、`:307` | 分区/内存已定 | 太晚 |

> 共 5 个候选点，真正可用 1～2 个（H3/H4）。

顺序上有硬约束：`HIVMPipelines.cpp:282-284` 明确写着“Partition after CV pipelining so it sees the IR cv-pipeline actually emits”，说明 pipeline 前后的 IR 形态差异很大，DAG 不能随便提前。

---

## 5. 推荐方案

### 5.1 推荐（A）：DAG 做成 analysis，入口在各自 pipeline pass

- **静态线**：在 `CVPipelining` 入口把 `WorklistBuilder + MsDagBuilder` 的产物暴露成统一的 `ScheduleDependencyGraph`；如果必须独立可见，就在 `MarkMultiBuffer` 之后、`CVPipelining` 之前加一个**只读的** `BuildScheduleDependencyGraph` pass。
- **动态线**：不新增 pass，**扩展现有 `DataDependencyAnalysisPass`**，让它按统一 schema 输出；`InterCoreTransferAndSync` 继续消费它。
- **自研排布器**：DAG 放在自己 pass 入口构建，复用构建库与 schema，不复用别的线的实例。

### 5.2 备选（B）：独立只读 DAG pass，紧邻 pipeline 之前

如果团队需要一个可以单独 dump/调试的 DAG，可以落一个独立 pass，但合同必须是：

1. 只读，不改写 IR；
2. 产物挂在 module 属性或 analysis cache 上，带失效条件；
3. pipeline 仍可自由重排，DAG 只是输入，不是结论。

### 5.3 备选（C）：独立 pass + 依次排布（同事方案）

只作为 **fallback baseline**：

- 当 pipeline 求解失败/退化时，用 DAG 的拓扑序做兜底；
- 不进入主路径，不把重排后的 IR 再交给 pipeline。

---

## 6. 为什么“pipeline 前先依次排布”不能作为主路径

1. **丢掉跨迭代自由度**：线性化后没有 `distance` 和 II 的选择空间，pipeline 只能在固定序上做局部调整。
2. **早期建图事实不全**：region / buffer / core / 多缓冲在 pipeline 前才逐步定下来；太早建图会漏边或建错边。这也是 TileLang 把 DAG 放在 `EstimateLatency` 之后、NPUIR 放在 `MarkMultiBuffer` 之后的原因。
3. **破坏 pipeline 自己的依赖假设**：
   - 动态线专门有 `ReorderOuterEventCarryPass` 处理顺序敏感；
   - HIVM 把 `PartitionAndBindSubBlock` 放在 pipeline 之后，明确要求看到 pipeline 真正产出的 IR；
   - 提前重排会让同步插入和分区看到另一套程序序。
4. **两条线 IR 层级不同**：TA 侧是 block 级（v2c/c2v/c2c），HIVM 侧是 WorkItem/TaskNode 级；同一份 DAG 实例无法跨层复用，只能共享 schema 和构建库。

---

## 7. 统一 DAG schema 建议

两条线共用同一套“节点 + 边”的数据模型，但各自构建：

| 元素 | 内容 |
|---|---|
| 节点 | 调度单元（TA 的 block / HIVM 的 WorkItem / TileLang 的 TaskNode） |
| 数据边 | `RAW / WAR / WAW`，带 `distance`（0 / ≥1 / -1 未解析） |
| 时间属性 | `latency`、`ii` |
| 资源属性 | `pipe mask`、`core mask`、`hbm mask` |
| 存储属性 | `read/write regions`、`storage id`、owner |
| 特殊边 | `owner_exclusion`、`resource`、`register_phase`、`stage_order` |

原则：

- **边必须可解释**：每条边记录来源（SSA、region 相交、资源掩码、用户 hint）；
- **未解析跨迭代用 -1 表示**，由求解器决定版本数，不在 DAG 阶段猜；
- **DAG 与调度结果分离**：DAG 不携带 stage/start_time，调度器自己填。

---

## 8. 验收清单

1. DAG pass 是否只读？是否在失败时不影响原 IR？
2. 建图位置是否在 region/core/buffer 事实稳定之后？
3. DAG 的边是否有来源标注，能否区分“证明不相交”和“保守保留”？
4. pipeline 失败时，拓扑序兜底是否可用且不改变正确性？
5. 两条线的 DAG 是否能映射到同一 schema（即使实例不同）？

---

## 9. 行号索引

### triton-ascend（Dynamic CV Pipeline）

| 内容 | 文件 | 行 |
|---|---|---|
| TTIR → linalg → dynamic pipeline | `third_party/ascend/backend/compiler.py` | 593-624 |
| dynamic pipeline 子 pass 顺序 | `third_party/ascend/lib/DynamicCVPipeline/AddDynamicCVPipeline.cpp` | 78-90 |
| SplitDataflow 子 pass 顺序 | `third_party/ascend/lib/DynamicCVPipeline/SplitDataflow.cpp` | 45-95 |
| DataDependencyAnalysis 依赖表 | `third_party/ascend/include/DynamicCVPipeline/SplitDataflow/DataDependencyAnalysis.h` | 105-126 |

### AscendNPU-IR（静态 CVP）

| 内容 | 文件 | 行 |
|---|---|---|
| core 推断 / AutoBlockify | `bishengir/lib/Dialect/HIVM/Pipelines/HIVMPipelines.cpp` | 228-237 |
| MarkMultiBuffer | 同上 | 240-257 |
| CVPipelining | 同上 | 267-278 |
| Partition 必须在 pipeline 之后 | 同上 | 282-284 |
| PlanMemory | 同上 | 307 |
| WorklistBuilder + SMS DAG | `bishengir/lib/Dialect/HIVM/Transforms/CVPipelining.cpp` | 3279-3380 |

### tilelang（参考）

| 内容 | 文件 | 行 |
|---|---|---|
| AutoSchedule 家族 pass 序 | `tilelang/ascend/pipeline.py` | 113-126 |
| ScheduleList 先递归后求解 | `src/ascend/transform/auto_schedule.cc` | 589-635 |
| AnalyzeDependencies | `src/ascend/transform/auto_schedule/dependency_analysis.cc` | 260+ |
