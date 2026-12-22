以下分析基于你本地的 AscendNPU-IR 源码，分支 `master`，commit `04ceffc2e`。


## 1. SMS 在 AscendNPU-IR 中的定位

SMS（Swing Modulo Scheduling，摆动模调度）是一种软件流水调度算法，通过交错执行不同循环迭代中的操作，提高硬件资源利用率，隐藏计算和数据搬运延迟。

在 AscendNPU-IR 中，SMS 被应用于 **HIVM 层的 Cube-Vector 混合流水调度（CV Pipelining）**。

它主要解决三个问题：

- Cube、Vector 和数据搬运操作应该在什么时间开始执行？
- 相邻两次循环迭代之间的启动间隔应该是多少？
- 每个 WorkItem 应该提前多少轮执行，才能形成高效流水？

当前实现的核心特点是 **基于 Cost Model 的静态调度，通过 SMS 计算流水阶段，再利用已有的 Preload 机制生成跨迭代流水代码**。

### 整体架构

```mermaid
flowchart TD
    A["HIVM IR · scf.for"] --> B["WorklistBuilder"]
    B --> C["WorkItem 划分"]
    C --> D{"调度算法"}
    D -->|Default| E["默认启发式调度"]
    D -->|SMS| F["MsDagBuilder"]
    F --> G["DAG1 · 计算节点"]
    G --> H["DAG2 · 搬运节点"]
    H --> I["DAG3 · 数据节点"]
    I --> J["MSCostModel · 执行时间估算"]
    J --> K["SmsScheduler"]
    K --> L["MsPartitioner"]
    L --> M["Preload 坐标与流水深度"]
    E --> N["CVPipelining"]
    M --> N
    K -. 调度失败 .-> E
    N --> O["带 preload_num 的 scope"]
    O --> P["CreatePreload"]
    P --> Q["跨迭代流水 IR"]
```

主入口位于 [CVPipelining.cpp:3271](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/CVPipelining.cpp:3271)。

---

## 2. 源码组织

SMS 的核心实现位于以下目录。

```text
bishengir/lib/Dialect/HIVM/
├── Transforms/
│   ├── CVPipelining.cpp
│   └── CreatePreload.cpp
└── Utils/
    ├── WorklistBuilder.cpp
    └── PipeSchedule/
        ├── MsDagBuilder.cpp
        ├── MsPartitioner.cpp
        ├── CostModel/
        │   └── MSCostModel.cpp
        └── Alg/Sms/
            ├── DDG.cpp
            ├── DagVerifier.cpp
            ├── ResMII.cpp
            ├── AsapAlap.cpp
            ├── DepthHeight.cpp
            ├── SwingOrder.cpp
            ├── MRT.cpp
            └── SmsScheduler.cpp
```

| 模块 | 核心职责 |
|---|---|
| `WorklistBuilder` | 将 MLIR 操作划分为 WorkItem |
| `MsDagBuilder` | 构建数据依赖图和搬运模型 |
| `MSCostModel` | 估算各节点的执行时间 |
| `ResMII` | 计算资源约束下的最小启动间隔 |
| `AsapAlap` | 计算节点时间窗口和移动自由度 |
| `DepthHeight` | 计算节点在依赖路径中的优先级 |
| `SwingOrder` | 确定节点调度顺序 |
| `MRT` | 检查模周期资源冲突 |
| `SmsScheduler` | 搜索可行调度方案 |
| `MsPartitioner` | 将调度结果映射为流水阶段 |
| `CreatePreload` | 将流水阶段转换为实际循环代码 |

其中最值得深入阅读的是 [SmsScheduler.cpp](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/PipeSchedule/Alg/Sms/SmsScheduler.cpp)。

---

## 3. 第一阶段：构建调度依赖图

### 3.1 WorkItem 划分

SMS 首先复用默认的 `WorklistBuilder`。

```cpp
auto defaultBuild = wlBuilder.build();

worklist = defaultBuild->worklist;
opToWorkItemMap = defaultBuild->opToWorkItemMap;
numMultibuffer = defaultBuild->resolvedMultibuffer;
```

WorkItem 是 CV 流水调度的基本计算单元，可以包含多个 MLIR 操作。

以一个类似 FlashAttention 的计算过程为例：

| WorkItem | 操作 | 执行单元 |
|---|---|---|
| WI0 | Q × Kᵀ | Cube |
| WI1 | Scale、Mask、Softmax | Vector |
| WI2 | P × V | Cube |
| WI3 | Normalize、Output | Vector |

SMS 保留这些 WorkItem 的操作归属关系，为它们计算新的执行时间和流水坐标。

源码见 [WorklistBuilder.cpp:1830](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/WorklistBuilder.cpp:1830)。

### 3.2 DAG1、DAG2、DAG3

`MsDagBuilder` 使用三层建图过程描述 Ascend NPU 上的计算和数据流。

#### DAG1：计算依赖图

每个 WorkItem 对应一个计算节点，通过 SSA 数据依赖、跨核数据传递等关系建立有向边。

```mermaid
flowchart LR
    A["WI0<br/>Cube"] --> B["WI1<br/>Vector"]
    B --> C["WI2<br/>Cube"]
    C --> D["WI3<br/>Vector"]
```

#### DAG2：插入搬运节点

根据 Ascend 的存储层次结构，在计算节点之间插入合成的 Transfer Node，显式建模数据搬运时间。

```mermaid
flowchart LR
    A["MTE2<br/>GM → L1"] --> B["MTE1<br/>L1 → L0"]
    B --> C["Cube"]
    C --> D["Fixpipe<br/>L0C → UB"]
    D --> E["Vector"]
    E --> F["MTE3<br/>UB → L1"]
    F --> G["MTE1"]
    G --> H["Cube"]
```

源码中的主要搬运规则如下。

| 数据流向 | 搬运单元 | 存储路径 |
|---|---|---|
| GM → Cube | MTE2 + MTE1 | GM → L1 → L0A/B |
| GM → Vector | MTE2 | GM → UB |
| Cube → Vector | Fixpipe | L0C → UB |
| Vector → Cube | MTE3 + MTE1 | UB → L1 → L0A/B |
| Cube → Cube | Fixpipe + MTE1 | L0C → L1 → L0A/B |
| Vector → Vector | 无额外搬运节点 | 直接依赖 |
| Vector → GM | MTE3 | UB → GM |
| Cube → GM | Fixpipe | L0C → GM |

合成搬运节点参与 SMS 时间调度，原始 IR 中的搬运操作仍归属于已有 WorkItem。

源码见 [MsDagBuilder.cpp:1036](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/PipeSchedule/MsDagBuilder.cpp:1036)。

#### DAG3：数据节点

DAG3 记录搬运数据的属性，包括：

- Shape、Dtype
- 元素字节数、总数据量
- 存储位置
- Producer 和 Consumer

这些数据节点为 Cost Model 和数据流分析提供信息，本身不占用 SMS 调度资源。

### 3.3 DDG 数据结构

最终参与 SMS 调度的是 DDG（Data Dependence Graph）。

```cpp
struct OpNode {
  int ordinal = 0;
  std::string name;
  std::string pipeline;
  int latency = 1;
  int issueTime = 1;
  bool isParallelUnit = false;
};
```

其中两个最重要的属性是：

- **latency**：从操作开始到结果可供消费者使用的时间。
- **issueTime**：操作占用硬件流水线资源的时间。

依赖边的结构为：

```cpp
struct DDGEdge {
  int src;
  int dst;
  int latency;
};
```

对依赖边 $u\rightarrow v$，调度需要满足：

$$
T_v \ge T_u + L_u
$$

其中 $T_u$ 为节点开始时间，$L_u$ 为生产者执行延迟。

源码见 [OpNode.h](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/include/bishengir/Dialect/HIVM/Utils/PipeSchedule/Alg/Sms/OpNode.h)、[DDG.cpp:33](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/PipeSchedule/Alg/Sms/DDG.cpp:33)。

---

## 4. 第二阶段：Cost Model 执行时间建模

这是 AscendNPU-IR 实现 SMS 时非常重要的一部分。

当前版本使用**分模块线性代价模型**，模型参数集中定义在 [MSCostParams.h](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/include/bishengir/Dialect/HIVM/Utils/PipeSchedule/CostModel/MSCostParams.h:89)。

基础公式为：

$$
Cost = a \times x+b
$$

结合不同的数据类型、搬运方向和硬件特性修正系数，最终转换为整数纳秒。

### 4.1 各模块的基础参数

| 模块 | 自变量 $x$ | 斜率 $a$ | 截距 $b$（μs） |
|---|---|---:|---:|
| Cube | 分形子块数量 | 6.06e-4 | 0.081 |
| Vector | 输入元素数量 | 2.40e-6 | 0.026 |
| MTE1 | 搬运字节数 | 5.54e-6 | 0.021 |
| MTE2 | 搬运字节数 | 6.39e-6 | 0.276 |
| MTE3 | 搬运字节数 | 5.65e-6 | 0.150 |
| Fixpipe | 搬运字节数 | 5.40e-6 | 0.137 |

### 4.2 Cube Cost

Cube 的计算量通过分形子块数量描述：

$$
x=s_m\times s_n\times s_k
$$

F16、BF16、I8 使用基础系数，F32 的斜率乘以 8。

例如，对于 F16 且 $x=512$ 的计算：

$$
Cost=0.000606\times512+0.081
$$

$$
Cost\approx391\ ns
$$

### 4.3 Vector Cost

Vector WorkItem 可能包含多个操作，因此采用逐操作估算后求和的方式。

$$
Cost_{vector}=
\sum_i(a\times r_{dtype}\times0.5\times N_i+b)
$$

其中：

- $N_i$ 为该操作输入张量中的最大元素数量。
- $r_{dtype}$ 为数据类型修正系数。
- $0.5$ 为 CV 1:2 配置的斜率修正系数。

当前模型对可计费的 Vector 操作统一使用这一公式，尚未针对 `vexp`、`vadd`、`vdiv` 等不同计算指令分别建模。

### 4.4 搬运 Cost

搬运时间由数据量和搬运方向决定。

以 MTE2 搬运 32 KiB 数据到 L1 为例：

$$
Cost=6.39\times10^{-6}\times32768+0.276
$$

$$
Cost\approx485\ ns
$$

### 4.5 将 Cost 写入 DDG

```cpp
ddgNode.latency = static_cast<int>(cost.costTime);
ddgNode.issueTime = static_cast<int>(cost.costTime);
```

然后重新刷新所有依赖边的延迟。

```cpp
result.ddg.refreshEdgeLatencies();
```

这里有两个值得注意的实现细节：

- 当前生产路径将 `latency` 和 `issueTime` 设置为相同数值。
- 调度器中的 `cycle` 在当前 Cost Model 下使用纳秒刻度，不能直接解释为 NPU 的物理时钟周期。

源码见 [MSCostModel.cpp](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/PipeSchedule/CostModel/MSCostModel.cpp:191)、[MsDagBuilder.cpp:1607](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/PipeSchedule/MsDagBuilder.cpp:1607)。

---

## 5. 第三阶段：SMS 核心调度算法

### 5.1 核心概念 II

II（Initiation Interval）表示相邻两次循环迭代的启动时间间隔。

假设某条计算链包含三个阶段：

```text
Load = 2
Cube = 4
Vector = 3
```

串行执行时，每次迭代需要 9 个时间单位。

软件流水允许不同迭代重叠执行。假设 II 为 4：

```text
时间       0   2   4   6   8   10  12  14  16
           ┆   ┆   ┆   ┆   ┆   ┆   ┆   ┆   ┆
迭代 0     LL  CCCC    VVV
迭代 1             LL  CCCC    VVV
迭代 2                     LL  CCCC    VVV
迭代 3                             LL  CCCC
```

更准确地用时间区间表示：

| 迭代 | Load | Cube | Vector |
|---|---|---|---|
| 0 | 0–2 | 2–6 | 6–9 |
| 1 | 4–6 | 6–10 | 10–13 |
| 2 | 8–10 | 10–14 | 14–17 |
| 3 | 12–14 | 14–18 | 18–21 |

进入稳态后，每隔 4 个时间单位即可启动一次新迭代。

**SMS 的目标是在满足数据依赖和硬件资源约束的条件下，尽量减小 II。**

### 5.2 SMS 主流程

对应 `smsSchedule()` 和 `trySchedule()`。

```mermaid
flowchart TD
    A["验证 DDG"] --> B["计算 ResMII"]
    B --> C["II = ResMII"]
    C --> D["计算 ASAP / ALAP / MOV"]
    D --> E["计算 Depth / Height"]
    E --> F["Swing Order 节点排序"]
    F --> G["初始化 MRT 资源表"]
    G --> H["选择下一个节点"]
    H --> I["计算可调度时间窗口"]
    I --> J{"存在可用资源槽？"}
    J -->|是| K["放置节点并预约资源"]
    K --> L{"全部完成？"}
    L -->|否| H
    L -->|是| M["时间归一化"]
    M --> N["生成 Stage 和调度结果"]
    J -->|否| O["II 加 1"]
    O --> P{"超过搜索上限？"}
    P -->|否| D
    P -->|是| Q["调度失败"]
```

---

## 6. ResMII：资源约束下界

经典模调度通常会考虑两个下界：

$$
MII=\max(ResMII,RecMII)
$$

- **ResMII** 由硬件资源占用决定。
- **RecMII** 由循环携带的递归依赖决定。

LLVM 的 MachinePipeliner 也使用这一计算方式。[LLVM MachinePipeliner](https://llvm.org/doxygen/MachinePipeliner_8cpp_source.html)

AscendNPU-IR 当前版本使用 ResMII 作为搜索起点。

### 6.1 资源分类

源码将流水线分为两类。

| 流水线 | 资源模型 | 参与 ResMII | 检查占用冲突 |
|---|---|---|---|
| Cube | 单占用 | 是 | 是 |
| Vector | 单占用 | 是 | 是 |
| Vector1 | 单占用 | 是 | 是 |
| Vector2 | 单占用 | 是 | 是 |
| MTE1 | 并行 | 否 | 否 |
| MTE2 | 并行 | 否 | 否 |
| MTE3 | 并行 | 否 | 否 |
| Fixpipe | 并行 | 否 | 否 |

生产路径中的 WorkItem 主要映射到 `cube` 和 `vector`。

### 6.2 计算公式

$$
ResMII=
\max\left(1,\max_{p\in P}
\sum_{v\in p}issueTime(v)\right)
$$

假设一个循环中包含：

| 节点 | Pipeline | Issue Time |
|---|---|---:|
| MMAD0 | Cube | 100 |
| MMAD1 | Cube | 150 |
| VEXP | Vector | 80 |
| VADD | Vector | 30 |
| LOAD | MTE2 | 300 |

则：

$$
ResMII=\max(100+150,\ 80+30)=250
$$

即使 MTE2 的估算时间达到 300，它仍然只通过数据依赖影响节点放置。当前资源模型允许多个 MTE2 操作并行占用相同时间槽。

**这意味着在访存密集型算子中，SMS 可能低估搬运带宽对实际吞吐量的限制。**

源码见 [ResMII.cpp:27](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/PipeSchedule/Alg/Sms/ResMII.cpp:27)。

---

## 7. ASAP、ALAP 和 Swing Order

确定候选 II 后，需要决定先调度哪些节点。

### 7.1 ASAP

ASAP（As Soon As Possible）表示仅考虑数据依赖时，节点最早可以开始执行的时间。

$$
ASAP(v)=
\max_{u\in Pred(v)}(ASAP(u)+L_u)
$$

源节点的 ASAP 为 0。

### 7.2 ALAP

ALAP（As Late As Possible）表示在给定时间范围内，节点最晚可以开始执行的时间。

当前实现使用：

$$
Horizon=\max(ASAP)+II
$$

对于非终点节点：

$$
ALAP(v)=
\min_{w\in Succ(v)}(ALAP(w)-L_v)
$$

### 7.3 MOV

MOV（Mobility）表示节点的调度自由度。

$$
MOV(v)=ALAP(v)-ASAP(v)
$$

MOV 越小，节点可调整的时间空间通常越有限。

### 7.4 示例

使用仓库单元测试中的 `makeDiamond()`：

```mermaid
flowchart LR
    A["MTE2<br/>Latency=2"] --> B["Cube<br/>Latency=4"]
    A --> C["Vector<br/>Latency=3"]
    B --> D["Fixpipe<br/>Latency=1"]
    C --> D
```

当 II = 4 时，源码测试给出的计算结果如下。

| 节点 | ASAP | ALAP | MOV | Depth | Height |
|---|---:|---:|---:|---:|---:|
| MTE2 | 0 | 3 | 3 | 0 | 6 |
| Cube | 2 | 5 | 3 | 4 | 4 |
| Vector | 2 | 6 | 4 | 3 | 3 |
| Fixpipe | 6 | 9 | 3 | 5 | 0 |

其中 Depth、Height 分别衡量节点沿前驱和后继方向的路径长度，当前实现采用当前节点的 latency 进行递推。

源码见 [AsapAlap.cpp](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/PipeSchedule/Alg/Sms/AsapAlap.cpp:48)、[DepthHeight.cpp](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/PipeSchedule/Alg/Sms/DepthHeight.cpp:25)。

### 7.5 Swing Order 的实现

Swing 是 SMS 算法中决定节点放置优先级的核心机制。

当前代码分为三个步骤。

**第一步，选择种子节点。**

优先级依次为：

1. ASAP 最大。
2. MOV 最小。
3. 节点编号最小。

对应源码：

```cpp
const HeapKey candidate{-asap[i], mov[i], i};
```

**第二步，从种子向前驱方向进行 Bottom-up 调度排序。**

优先选择 Depth 较大的前驱，MOV 较小的节点优先。

```cpp
heap.emplace(-depth[edge.src], mov[edge.src], edge.src);
```

**第三步，对剩余分支进行 Top-down 排序。**

当某个节点的所有前驱均已进入调度顺序后，根据 Height 和 MOV 选择节点。

```cpp
branch.emplace(-height[i], mov[i], i);
```

对于上面的菱形图，得到的调度顺序为：

```text
Fixpipe → Cube → Vector → MTE2
```

这里的顺序表示调度器为节点寻找执行时间的先后次序。最终实际执行仍然遵循数据依赖。

源码见 [SwingOrder.cpp:42](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/PipeSchedule/Alg/Sms/SwingOrder.cpp:42)。

---

## 8. MRT：如何解决跨迭代资源冲突

MRT（Modulo Reservation Table，模预约表）是实现 Modulo Scheduling 的核心数据结构。

假设 II = 5，一个节点在时间 $t$ 开始执行，则它对应的资源槽为：

$$
slot=t\bmod5
$$

因此时间 1、6、11、16 都映射到同一个资源槽。

这是因为不同循环迭代会以 II 为间隔重复执行，在稳态下，这些时间位置可能发生资源竞争。

如果一个节点的 `issueTime` 为 $d$，则需要检查：

$$
(t+k)\bmod II,\quad k=0,\ldots,d-1
$$

对应源码：

```cpp
for (int offset = 0; offset < duration; ++offset)
  if (iter->second[modulo(cycle + offset, ii)] != -1)
    return false;
```

例如，某个 Vector 操作从时间 4 开始，占用两个时间单位。

| 资源槽 | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Vector | 占用 | 空闲 | 空闲 | 空闲 | 占用 |

新的 Vector 操作即使安排在时间 5，也会因为映射到槽 0 而发生冲突。

源码见 [MRT.cpp:46](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/PipeSchedule/Alg/Sms/MRT.cpp:46)。

### 8.1 节点放置策略

`placeNode()` 根据已经完成调度的邻居，计算当前节点的执行时间边界。

下界由前驱决定：

$$
LB(v)=\max_{u\in Pred_{scheduled}(v)}
(T_u+L_u)
$$

上界由后继决定：

$$
UB(v)=\min_{w\in Succ_{scheduled}(v)}
(T_w-L_v)
$$

| 条件 | 放置策略 |
|---|---|
| 首个节点 | 从 ASAP 开始 |
| 只有已调度前驱 | 从下界向更晚时间搜索 |
| 只有已调度后继 | 从上界向更早时间搜索 |
| 前驱和后继均已调度 | 选择靠近 ASAP 的边界，在窗口内搜索 |
| 下界大于上界 | 当前 II 调度失败 |

每个节点最多搜索一个 II 范围内的候选位置。

源码见 [SmsScheduler.cpp:45](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/PipeSchedule/Alg/Sms/SmsScheduler.cpp:45)。

### 8.2 II 搜索策略

核心代码可以简化为：

```cpp
int startII = computeResMII(ddg);

for (int ii = startII; ii <= startII + maxIISearch; ++ii) {
  auto result = trySchedule(ddg, ii);
  if (result)
    return result;
}

return std::nullopt;
```

默认 `maxIISearch = 20`。

因此总共最多尝试 21 个 II 值，每次失败后重新进行排序、资源预约和节点放置。

这是一个**有界贪心搜索算法**，返回首次找到的可行解，无法保证获得全局最优解。

---

## 9. 完整调度实例

使用仓库中 `SmsSchedulerTest.cpp` 的 `makeWide()` 测试图，可以直观看到 SMS 如何处理资源冲突。

```mermaid
flowchart LR
    A["Load A<br/>2"] --> C["Cube<br/>4"]
    B["Load B<br/>2"] --> C
    C --> D["Vec Add<br/>2"]
    C --> E["Vec Mul<br/>3"]
    D --> F["Fixpipe<br/>1"]
    E --> F
```

资源下界为：

$$
ResMII=\max(4,2+3)=5
$$

Swing Order 得到：

```text
Fixpipe → Vec Mul → Vec Add → Cube → Load A → Load B
```

首先将 Fixpipe 放置在时间 9，Vec Mul 放置在时间 6。此时 Vec Add 最晚可以在时间 7 开始，但它与 Vec Mul 存在资源冲突。

下面可以依次选择 Add 的候选起点，观察 MRT 如何排除冲突位置，再查看前驱回推和时间归一化的结果。

最终调度结果中，Cube 可以与上一轮迭代的 Vector 计算交错执行。以上数值依据源码算法和单测输入推演，采用单测中的抽象时间单位。

测试源码见 [SmsSchedulerTest.cpp:67](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/unittests/Dialect/HIVM/PipeSchedule/SmsSchedulerTest.cpp:67)。

---

## 10. 第四阶段：调度结果如何转换为 Preload

SMS 完成后返回以下结构。

```cpp
struct ScheduleResult {
  int ii;
  std::map<int, int> nodeToCycle;
  std::map<int, int> nodeToStage;
  int stageCount;
};
```

### 10.1 从 Cycle 转换到 Stage

如果调度过程中产生了负时间，首先将所有节点整体平移，使最早时间为 0。

然后计算：

$$
Stage(v)=\left\lfloor\frac{T_v}{II}\right\rfloor
$$

一个节点包含两个时间坐标：

$$
T_v=Stage(v)\times II+Slot(v)
$$

- Stage 表示节点位于第几个流水阶段。
- Slot 表示节点在单个模周期内的位置。

### 10.2 从 Stage 转换到 Preload

`MsPartitioner` 根据计算节点的 Stage 范围确定流水深度：

$$
Depth=S_{max}-S_{min}+1
$$

每个 WorkItem 对应的预加载坐标为：

$$
PreloadNum(v)=S_{max}-Stage(v)
$$

假设调度结果为：

| WorkItem | Raw Stage | 归一化 Stage | preload_num |
|---|---:|---:|---:|
| WI0 | 2 | 0 | 3 |
| WI1 | 3 | 1 | 2 |
| WI2 | 3 | 1 | 2 |
| WI3 | 5 | 3 | 0 |

最终流水深度为 4。

这里有三个重要特性：

- 多个 WorkItem 可以位于同一 Stage。
- 中间空缺的 Stage 会被保留。
- 合成搬运节点参与时间调度，但不直接扩展 WorkItem 的流水深度。

源码见 [MsPartitioner.cpp:142](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/PipeSchedule/MsPartitioner.cpp:142)。

### 10.3 写回 MLIR

`CVPipelining` 将调度结果安装到自身状态中。

```cpp
msPipelineDepth = partition.pipelineDepth;
numMultibuffer = partition.pipelineDepth;
```

然后对每个 WorkItem 创建带属性的 `scope.scope`。

简化后的 IR 类似：

```mlir
scf.for %i = %c0 to %N step %c1 {
  scope.scope {
    // Cube computation
    scope.return
  } {
    hivm.preload_num = 1 : i32,
    hivm.max_preload_num = 2 : i32
  }

  scope.scope {
    // Vector computation
    scope.return
  } {
    hivm.preload_num = 0 : i32,
    hivm.max_preload_num = 2 : i32
  }
}
```

后续 `CreatePreload` 根据这些属性调整循环边界、迭代变量、执行条件以及多缓冲访问。

以两级流水为例，其逻辑效果为：

| 物理循环轮次 | Cube | Vector |
|---|---|---|
| 0 | 计算第 0 块 | 空闲 |
| 1 | 计算第 1 块 | 计算第 0 块 |
| 2 | 计算第 2 块 | 计算第 1 块 |
| 3 | 计算第 3 块 | 计算第 2 块 |
| 排空阶段 | 空闲 | 计算第 3 块 |

**当前实现真正传递到 CV 流水代码生成阶段的是 WorkItem 的阶段坐标和流水深度。** SMS 计算得到的精确模周期时间槽主要用于调度决策，代码生成阶段没有逐个按 `nodeToCycle` 发射硬件指令。

源码见 [CVPipelining.cpp:2350](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/CVPipelining.cpp:2350)、[CreatePreload.cpp:497](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/CreatePreload.cpp:497)。

---

## 11. 如何启用和调试 SMS

### Pass 级别

```bash
bishengir-opt \
  -cv-pipelining="pipeline-mode=skew scheduler=sms" \
  -allow-unregistered-dialect \
  input.mlir
```

### 编译器级别

相关编译选项为：

```bash
--enable-preload=true
--set-cv-pipeline-mode=skew
--enable-scheduler-alg=sms
```

### 调试日志

在支持 LLVM Debug 的构建中，可以使用：

```bash
-debug-only=ms-preload-scheduler
```

观察以下信息：

- DAG1、DAG2、DAG3 的 DOT 图。
- 各节点 Cost Model 的输入和执行时间。
- ResMII 和 II 搜索范围。
- 节点放置失败的原因。
- 最终流水阶段数量。

代码还会向标准错误输出调度状态。

```text
[MS_STATUS] status=attempt
[MS_STATUS] status=success
[MS_STATUS] status=fallback
```

如果希望调度失败时直接报错，可以增加：

```bash
--sms-fail-on-fallback=true
```

### 当前启用条件

| 条件 | 当前实现 |
|---|---|
| 硬件架构 | Reg-based 架构（A5） |
| 流水模式 | Skew / Preload |
| 调度算法 | 显式选择 SMS，默认使用 Default |
| WorkItem | 默认划分成功，循环模式至少两个 WorkItem |
| 跨 WorkItem 循环携带依赖 | 触发回退 |
| 调度失败 | 默认回退到 Default |

SMS 集成在原有的 `CVPipelining` 路径中。直接进入 PipelineV2 的函数会绕过这条 SMS 路径。

源码见 [Passes.td:1728](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/include/bishengir/Dialect/HIVM/Transforms/Passes.td:1728)、[HIVMRegbasePipelines.cpp:429](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Pipelines/regbase/HIVMRegbasePipelines.cpp:429)。

---

## 12. 当前 SMS 实现的局限与优化方向

从源码来看，当前 SMS 已经具备完整的 DAG 建模、代价估算、模调度和 Preload 映射流程，但仍有几个明显的优化空间。

| 方面 | 当前实现 | 潜在优化方向 |
|---|---|---|
| Cost Model | 分模块线性模型 | 非线性回归、实测数据校准 |
| 资源模型 | Cube/Vector 单占用 | 建模流水线吞吐能力和多发射 |
| 搬运模型 | MTE、Fixpipe 允许并行占用 | 引入带宽和并发容量约束 |
| 循环依赖 | 不支持跨 WorkItem RecMII | 引入带迭代距离的依赖边 |
| 内存约束 | SMS 搜索阶段未直接约束 UB/L1 容量 | 联合调度与内存规划 |
| II 搜索 | 固定增加最多 20 | 自适应搜索范围和回溯 |
| 代码生成 | Stage 级别映射 | 更细粒度地利用时间槽信息 |

### 12.1 RecMII 尚未实现

这一点会直接影响带递归计算的算子。

例如：

$$
S_i=f(S_{i-1},X_i)
$$

如果生产者和消费者属于不同 WorkItem，当前 SMS 会拒绝该调度，并触发 `LoopCarriedDep` 回退。

同一 WorkItem 内的循环携带依赖可以通过已有的 `iter_args/yield` 代码生成机制保留。

源码见 [MsDagBuilder.cpp:858](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/PipeSchedule/MsDagBuilder.cpp:858)。

### 12.2 Cost Model 的精度

结合你之前关注的 **XGBoost Regressor**，这里存在一个直接的研究方向，即使用机器学习模型提高 SMS 的执行时间预测精度。

当前 Cost Model 的输入比较有限，可以扩展为：

| 特征类别 | 可选特征 |
|---|---|
| 算子特征 | OpType、Dtype、指令类别 |
| Shape 特征 | M、N、K、Rank、Tile Size |
| 存储特征 | 数据量、Stride、Alignment |
| 硬件特征 | Pipeline、存储层次、芯片型号 |
| 执行特征 | Broadcast、Transpose、融合操作数量 |

预测目标可以分别设置为：

$$
\hat{Latency}=XGBoost(X)
$$

$$
\hat{IssueTime}=XGBoost(X)
$$

仓库已经提供了抽象的 [CostModel.h](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/include/bishengir/Dialect/HIVM/Utils/PipeSchedule/CostModel/CostModel.h)，适合接入新的代价模型。若需要独立预测 latency 和 issueTime，还需要扩展现有的 `CostResult` 和回填逻辑。

评价新模型时，应同时考察预测误差、II、流水深度、峰值内存占用以及最终算子在 NPU 上的实测执行时间。

---

## 13. 总结

AscendNPU-IR 中 SMS 的核心逻辑可以归纳为：

$$
\boxed{
WorkItem
\rightarrow DDG
\rightarrow CostModel
\rightarrow ResMII
\rightarrow SwingOrder
\rightarrow MRT
\rightarrow Stage
\rightarrow Preload
}
$$

其中，**Cost Model 决定调度器看到的执行代价，SMS 决定计算任务的时间布局，Preload 机制负责实现跨迭代流水。**

当前版本尤其值得研究的三个方向是：

1. **Cost Model 精度**，直接影响关键路径和流水阶段划分。
2. **硬件资源建模**，决定预测 II 与实际吞吐能力的吻合程度。
3. **调度与内存规划的联合优化**，决定流水深度带来的性能收益能否在有限片上内存下实现。

本次分析基于源码、单元测试及调度算法推演。当前工作区没有可用的 `bishengir-opt` 构建产物，因此未进行实际 Pass 执行和 NPU 性能验证。另外，仓库中的 [SMS 基础集成测试](D:/EarlyStart/新建文件夹/AscendNPU-IR/bishengir/test/Dialect/HIVM/cv-pipelining-sms-basic.mlir:4) 已标记为 `XFAIL`，其注释说明新 Cost Model 改变了原有的流水深度预期，相关参数仍在调优。

