# TileLang AutoSchedule：从一条循环到同步 ID（详解版）

> **代码基线**：`D:\Project\Triton\代码\flow\tilelang`
> remote `https://github.com/tile-ai/tilelang.git`，branch `main`，HEAD `a9748cff`，`VERSION 0.1.16`
> **对照材料**：《释放昇腾 950 算力潜能：TileLang@Ascend 高性能原理剖析》
> **整理日期**：2026-12-21
>
> 这份文档是上一版的扩写：把术语先讲成人话，再逐层落到代码。
> 只讲 Ascend AutoSchedule，不展开 SMS。

---

## 阅读指南

全文分三层，可以按需要停：

| 层 | 章节 | 需要看代码吗 | 读完能回答 |
|---|---|---|---|
| **入门** | 1-4 | 不需要 | 为什么要流水、k/r/b 是什么、三条约束在说什么 |
| **进阶** | 5-7 | 少量 | 解怎么变成代码、文章和本仓怎么对应、同步 ID 怎么来 |
| **深入** | 8-10 | 需要 | 完整映射链、边界与坑、逐条对照与 FAQ |

建议第一遍只读 1-4 章，不碰任何代码。

### 术语表（先扫一眼，后面会反复用）

| 术语 | 人话解释 |
|---|---|
| **pipe（流水/执行单元）** | 芯片里能独立干活的一条流水线：搬数据的 MTE1/2/3、算矩阵的 Cube、算向量的 Vector、搬结果的 Fixpipe、做控制的 Scalar |
| **FIFO** | 同一条 pipe 里的指令严格按发出顺序执行，不能插队 |
| **迭代（iteration）** | 循环的一次执行，比如 `for i in range(N)` 里的第 i 轮 |
| **II（Initiation Interval）** | 流水稳定后，相邻两轮迭代**开始**的时间间隔 |
| **stage（级）** | 一个任务属于流水的第几“级”；级数越大，它相对当前迭代越晚 |
| **phase（相位）** | 一个任务在**一个 II 周期内**的发射位置，取值 `[0, II)` |
| **buffer 版本（version）** | 同一块片上存储开了几份（几槽），用来让不同迭代的数据同时存在 |
| **slot（槽）** | 多版本 buffer 里的具体一份 |
| **epoch（轮次）** | 用来数“这是第几次使用这块存储”的时钟；可以是循环下标，也可以是物理计数器 |
| **flag / event id** | 硬件同步信号和它的编号；生产者 set，消费者 wait |
| **owner（属主）** | 某个多版本 buffer 由哪个循环负责轮换 |
| **ring buffer（环）** | V 个槽循环使用：第 e 轮用第 `e % V` 槽 |
| **DAG** | 有向无环图，节点是操作，边是“必须先后”的依赖 |

---

# 第 1 章 先看一条最普通的循环

## 1.1 代码长这样

```python
for i in range(N):
    load  A[i]  -> UB      # MTE2：从全局内存搬到片上
    B[i] = f(A[i])         # Vector：在片上算
    store B[i]  -> GM      # MTE3：从片上写回全局内存
```

三条语句，正好落在三条不同的 pipe 上：

```text
MTE2  ── load ──►  UB  ── Vector ──►  UB  ── MTE3 ──►  GM
```

## 1.2 不做流水会怎样

如果不做任何重排，第 i 轮必须等第 i-1 轮全部做完：

```text
时间 →
轮 0:  [load 40][compute 60][store 30]
轮 1:                                    [load 40][compute 60][store 30]
轮 2:                                                                  ...
```

每一轮 130 个周期，三条 pipe 轮流干活，任意时刻只有一条在忙。
**硬件利用率大约 1/3。**

## 1.3 做流水会怎样

关键观察：**load 第 i+1 轮，和 compute 第 i 轮，用的是不同的 buffer，可以同时进行。**

只要开两份 buffer（double buffer）：

```text
时间 →        0    40   60   100  120  160  180  220
MTE2  load0  [====]
Vector comp0      [======]
MTE3  store0                [==]
MTE2  load1             [====]              ← 和 comp0 尾部重叠
Vector comp1                  [======]
MTE3  store1                            [==]
MTE2  load2                        [====]
...
```

稳定后，每 60 个周期就启动一轮：

```text
II = 60
```

三条 pipe 的占用：

```text
MTE2   : 40/60 ≈ 67%
Vector : 60/60 = 100%   ← 瓶颈
MTE3   : 30/60 = 50%
```

**流水优化的目标，就是把这个 60 压到尽可能小。**
本例里 Vector 已经满了，所以 60 就是下限。

## 1.4 本章要点

1. 流水 = 让不同迭代的不同 pipe 同时干活。
2. 能做到的前提是 **buffer 有多份**。
3. 衡量指标是 **II**：稳定后每轮隔多久启动。
4. II 的下限由最忙的那条 pipe 决定。

---

# 第 2 章 三个数字：k、r、b

## 2.1 为什么要三个数字

上面的时间线里，每个任务有两个属性：

- 它属于**第几级**（跨迭代错开多少）；
- 它在**一个周期内的哪个位置**发射。

再加上“buffer 开几份”，正好三个数字：

| 符号 | 名字 | 作用 |
|---|---|---|
| `k_i` | stage（级） | 决定任务 i 跨迭代错开几级 |
| `r_i` | phase（相位） | 决定任务 i 在 `[0, II)` 内的发射位置 |
| `b_m` | versions（版本数） | 决定存储 m 开几份 |

任务 i 的启动时刻：

```text
S_i = k_i * II + r_i,    0 <= r_i < II
```

第 n 轮迭代里，同一个任务 i 的启动时刻就是：

```text
S_i + n * II
```

## 2.2 用第 1 章的例子算一遍

取 `II = 60`，三个任务的 latency：

```text
load    L = 40
compute C = 60
store   S = 30
```

| 任务 | S_i | k_i | r_i | 解释 |
|---|---|---|---|---|
| load | 0 | 0 | 0 | 第 0 轮一开始就搬 |
| compute | 40 | 0 | 40 | 等 load 的 40 个周期 |
| store | 100 | 1 | 40 | 等 compute 的 60 个周期；100 = 1×60 + 40 |

注意 store 的 `k=1`：它已经属于“下一级”了。
这就是文章说的“把 P 和 O 往后移一个 cycle，给后续迭代的 S 腾位置”。

## 2.3 b 怎么由 II 反推

load 第 i 轮用第 `i % b` 个槽。
load 第 `i+b` 轮会重新用回第 i 轮的槽，所以必须等第 i 轮的 compute 读完：

```text
S_load(i+b) >= S_comp(i) + C
```

代入 `S = k*II + r`：

```text
(i+b)*II + r_load >= i*II + r_comp + C
b*II >= r_comp + C - r_load
```

本例：

```text
b*II >= 40 + 60 - 0 = 100
b >= ceil(100 / 60) = 2
```

所以 **II=60 至少需要 2 份 buffer**。
如果只有 1 份，`b*II = 60 < 100`，不成立，load 必须等到 compute 读完，II 会被拖大。

这正是文章里“存储复用与调度联合建模”的核心：
**II 和 b 是互相牵制的**，不能先定一个再算另一个。

## 2.4 本章要点

1. `S = k*II + r`：k 管跨迭代，r 管周期内。
2. `b` 不是拍脑袋定的，由“多久之后要复用这个槽”反推。
3. II 越小，往往需要越多 buffer；buffer 不够，II 就压不下去。

---

# 第 3 章 三条约束，用人话讲

流水合法，必须同时满足三件事。

## 3.1 数据依赖：消费者不能早于生产者

```text
生产者 u 在 S_u 启动，经过 L_u 个周期产出数据；
消费者 v 必须在 S_u + L_u 之后才能启动。
```

公式：

```text
S_v >= S_u + L_u
```

如果有跨迭代依赖（比如第 i 轮的结果要给第 i+d 轮用），就写成：

```text
S_v + d*II >= S_u + L_u
```

本例：

```text
S_comp >= S_load + 40        → 40 >= 0 + 40   ✅
S_store >= S_comp + 60       → 100 >= 40 + 60 ✅
```

## 3.2 buffer 复用：新数据不能覆盖还没读完的旧数据

这就是 2.3 那条：

```text
S_w + b_m*II >= S_u + L_u
```

- `w`：下一次写这个槽的任务；
- `u`：上一次读这个槽的任务；
- `b_m`：隔多少轮才会复用同一槽。

再加上容量约束：

```text
Σ (b_m * size_m) <= C_scope
```

也就是：所有 buffer 的“份数 × 单份大小”加起来，不能超过这级存储的容量。

## 3.3 资源互斥：同一条 pipe 不能同时干两件事

同一条 pipe 上的两个任务 i、j，必须分出先后。
引入一个布尔变量 `O_ij`：

- `O_ij = True`：i 在 j 前面；
- `O_ij = False`：j 在 i 前面。

如果 i 在前，需要满足两条：

```text
r_j - r_i >= H_i                 （本周期的先后）
(r_i + II) - r_j >= H_j          （下一周期回绕后也不能撞）
```

为什么要第二条？因为流水是周期重复的：
本周期 j 排在 i 后面，但**下一周期 i 又会重新发射**（位置是 `r_i + II`），
所以还要保证 j 和“下一周期的 i”也不重叠。

这就是文章强调的“周期内 + 跨周期回绕”两条不等式。

## 3.4 三条约束放在一起

| 约束 | 管什么 | 直观解释 |
|---|---|---|
| 数据依赖 | 正确性 | 数据没到不能算 |
| buffer 复用 + 容量 | 正确性 + 空间 | 槽没空不能覆盖；总空间不能超 |
| 资源互斥 | 硬件 | 一条 pipe 一次只能干一件事 |

## 3.5 本章要点

1. 三条约束缺一不可：少了数据依赖会算错，少了 buffer 约束会覆盖，少了资源约束会撞车。
2. 资源约束的难点在“跨周期回绕”，不是普通的先后。
3. buffer 约束把“时间（II）”和“空间（b）”绑在一起。

---

# 第 4 章 为什么不能直接解，要二分

## 4.1 直接解的问题

目标是 `min II`，但约束里有：

```text
k_i * II
b_m * II
```

两个未知整数相乘，这是**非线性整数规划**。
直接扔给求解器，时间不可控，编译期等不起。

## 4.2 固定 II，非线性就变线性

如果先把 II 猜成一个常数 `II_mid`：

```text
k_i * II_mid   → 常数 × 未知整数 k_i     （线性）
b_m * II_mid   → 常数 × 未知整数 b_m     （线性）
```

于是问题变成：

> 给定 `II_mid`，是否存在一组 `(k, r, b, O)` 满足全部约束？

这是一个**线性整数可行性问题**，可以交给 Z3 这类 SMT 求解器。

## 4.3 二分找最小 II

```text
下界 lo = 物理下界
上界 hi = 一个肯定可行的值（比如串行总长）

while lo < hi:
    mid = (lo + hi) // 2
    if 存在可行解(mid):
        hi = mid          # 还能更小
    else:
        lo = mid + 1      # 必须更大
return lo
```

代码里就是 `z3_scheduler.py:425` 的 `while ii_lower < ii_upper`。

## 4.4 下界怎么来

`_period_lower_bound`（`z3_scheduler.py:257-273`）取三者最大：

1. **单任务最大 II**：`max(iis)`；
2. **资源团下界**：找一组两两互斥的任务（团），把它们的 II 加起来；
3. **自依赖下界**：如果任务依赖自己（跨 d 轮），`ceil(latency / d)`。

这三条都是必要条件，能先把大量不可能的区间剪掉。

## 4.5 求解失败怎么办

两种处理：

- 文章：继续放大 II，直到可行；
- 本仓：如果整个搜索都失败，**退化成串行**（`z3_scheduler.py:565-580`）：

```python
start_times[i] = start_times[i-1] + latencies[i-1]
best_ii = max(sum(latencies), 1)
buffer_versions = [1] * len(buffer_sizes)
```

宁可慢，不出错。

## 4.6 本章要点

1. 非线性来自 `k*II` 和 `b*II`。
2. 固定 II 后变成线性可行性，二分收敛。
3. 下界剪枝 + 失败退化，是工程上能用的关键。

---

# 第 5 章 从“解”到“代码”：四件事

求解器只给出数字。要变成能跑的代码，还要做四件事。

## 5.1 指令重排

按 `r_i`（相位）从小到大排；同一相位时，**stage 大的先发**。

为什么 stage 大的先发？
因为 stage 大代表它属于更晚的逻辑迭代，先发它可以让较早的迭代先释放资源。

本仓对应（`auto_schedule.cc:1420-1436`）：

```cpp
phys_time(node) = start_time - stage * ii
// 按 phys_time 升序；相等时 stage 大的在前
```

## 5.2 生成流水结构

文章的说法是：展开成

```text
Prologue（预热）
Steady-State（稳态）
Epilogue（排空）
```

本仓的做法不是文本展开，而是**延长循环 + 平移下标**
（`lower_scheduled_tir.cc:441-500`）：

```cpp
extent = extent + step * (max_stage - min_stage);
substitution: loop_var -> loop_var - step * (stage - min_stage)
```

也就是：

- 循环多跑 `max_stage - min_stage` 轮；
- 每个 stage 的语句用“往前挪”的下标；
- 用 `if` 把预热/排空阶段的越界访问挡住。

效果等价于 prologue/steady/epilogue，但不用把循环体复制三份。

## 5.3 多 buffer 物化

求解得到 `b_m = V`，就把 buffer 从

```text
buffer[...]
```

变成

```text
buffer[V, ...]
```

访问时下标变成：

```text
buffer[e % V, ...]
```

本仓对应（`materialize_multi_buffer.cc:99-108, 252-265`）。

## 5.4 自动同步

对每条依赖，在生产者后面插 `set_flag`，消费者前面插 `wait_flag`。

flag 的编号不能随便给，必须让“第 e 轮写第几个槽”和“第 e 轮用第几号 flag”一致：

```text
flag_id = e % V + base
```

本仓对应（`insert_sync.cc:3087-3096`）。

## 5.5 本章要点

1. 求解给数字，代码生成做四件事：重排、流水化、多版本、同步。
2. 四件事里最容易错的是第 4 件：**flag 编号必须和数据槽一致**。

---

# 第 6 章 术语校准：文章 vs 本仓

文章和本仓说的是同一件事，但用词不完全一样。先把它们对上。

| 文章 | 本仓 | 说明 |
|---|---|---|
| `k_i`（发射阶段） | `stage = start / II` | 完全对应 |
| `r_i`（周期内相位） | `start - stage*II` | 完全对应 |
| `b_m`（Buffer 版本数） | `buffer_versions[i]` / `MultiBufferInfo::num_versions` | 完全对应 |
| `O_ij`（资源顺序） | Z3 里的 `O_i_j` | 完全对应 |
| `L_i`（数据完成等待） | `latency` | 对应 |
| `H_i`（硬件占用间隔） | `ii`（Initiation Interval） | 对应 |
| `S_i = k_i*II + r_i` | `start_vars = k*II + r` | 完全对应 |
| 容量 `Σ b*size <= C` | `Σ buffer_vars*size <= cap` | 完全对应 |
| 数据依赖 `S_v + d*II >= S_u + L_u` | `start_v - start_u >= latency - II*distance` | 符号相反，含义相同 |
| 缓冲复用 `S_w + b*II >= S_u + L_u` | 负 distance + `buffer_vars` | 编码方式不同 |
| 二分 + Z3 | 二分 + Z3 | 完全对应 |
| 同步 ID | `FlagDomain` + `base_id` + `event_id` | **语义有差异，见下** |

## 6.1 关键差异：同步 ID 和物理 buffer 是不是一一绑定

文章的做法：

```text
变量 tensor → 同步 ID → 物理 buffer
```

- 每个变量要有一个 ID；
- ID 和物理 buffer 一一对应；
- buffer 的尺寸作为待求变量。

本仓的做法：

```text
存储 storage → 版本数 V
依赖 → 同步通道 → base_id
第 e 轮 → 槽位 = e % V，flag = e % V + base
```

- 不要求 ID 和物理 buffer 一一对应；
- 槽位由 **epoch 取模** 决定；
- 同步 ID 只是 `base + e%V`。

为什么可以这样？
因为一旦“数据槽”和“flag 号”都用同一个 `e % V`，
它们天然同步，不需要再为每个变量单独分配一个物理 buffer。

**这是理解本仓和文章差异的关键一句话。**

## 6.2 本章要点

1. k/r/b/O、三条约束、二分，两边完全一致。
2. 差异只在“同步 ID 怎么和 buffer 绑定”：文章是一一绑定，本仓是取模对齐。

---

# 第 7 章 本仓的完整链路

现在进入代码。按 pass 顺序走（`pipeline.py:116-125`）：

```text
MaterializeScheduleUnits
AssignCore
AnnotateMultiBufferEligible
EstimateLatency
AutoSchedule          ← 求 k/r/b，输出 II、start、V
PrepareMultiBuffer    ← 把 V 变成计划（owner/mode/counter）
ResolveCore
InsertSync            ← 依赖 → SyncPoint → flag id
MaterializeMultiBuffer← buffer 加版本维，下标 = e % V
LowerScheduledTIR
```

下面分两半讲：**A 半是 buffer**，**B 半是同步**。

---

## 7.1 A 半之一：变量怎么归一成 storage

依赖分析里，所有 buffer 都取 `buffer->data` 当身份
（`dependency_analysis.cc:414-418`）：

```cpp
const Var &lhs_storage = lhs.region->buffer->data;
const Var &rhs_storage = rhs.region->buffer->data;
```

同一块存储的 view / reshape / 切片共享同一个 `data` Var。
更细的“同址证明”由 `BufferAliasAnalyzer` 负责
（`buffer_alias_analysis.h:64`）。

**这一层解决的是：“哪些 buffer 其实是同一块存储”。**

---

## 7.2 A 半之二：Z3 怎么求 V

### 7.2.1 C++ 侧准备了什么

`auto_schedule.cc` 在调用求解器前，组装这些输入（`:947-1060`）：

| 输入 | 含义 |
|---|---|
| `latencies[i]` | 任务 i 的延迟 |
| `iis[i]` | 任务 i 的占用间隔 |
| `resource_flags[i]` | 任务 i 用哪些 pipe（位掩码） |
| `data_deps` | `(i, j, distance, latency)` |
| `resource_deps` | 无序对：抢同一 pipe 的任务 |
| `owner_exclusion_deps` | 两个 owner 共用一条物理环 |
| `pipe_order_deps` | 同 pipe 的源序（manual 模式） |
| `stage_order_deps` | `k_u <= k_w` |
| `storage_sizes` | 每个 buffer 单份字节数 |
| `memory_groups` | `[容量, buffer 下标...]` |
| `num_stages` | 版本数上界 `Bmax` |

然后调用（`auto_schedule.cc:1383`）：

```cpp
z3_schedule_loop_func(num_stages, latencies, iis, resource_flags,
                      data_deps, resource_deps, owner_exclusion_deps,
                      pipe_order_deps, storage_sizes, memory_groups,
                      stage_order_deps, enable_offset, manual_stages,
                      manual_schedule, register_phase_deps);
```

### 7.2.2 Python 侧做了什么

`z3_scheduler.py:276` 的 `z3_schedule_loop_python`：

1. 建三个变量组（`:442-448, 461`）：

```python
k_vars = [z3.Int(f"k_{i}") for i in range(n)]
r_vars = [z3.Int(f"r_{i}") for i in range(n)]
start_vars = [k_vars[i] * ii_mid + r_vars[i] for i in range(n)]
buffer_vars = [z3.Int(f"buf_{i}") for i in range(len(buffer_sizes))]
```

2. 加约束：

| 约束 | 代码 |
|---|---|
| `k >= 0`，`0 <= r < II` | `:449-453` |
| `1 <= b <= num_stages` | `:462-463` |
| 容量和 | `:469` |
| 数据依赖 | `:479` |
| 缓冲复用（负 distance） | `:481-486` |
| 资源顺序 + 回绕 | `:497-509` |
| owner 互斥 | `:513-522` |
| 阶段顺序 | `:525-528` |
| 寄存器相位 | `:476-477` |

3. 二分（`:425`）：

```python
while ii_lower < ii_upper:
    ii_mid = (ii_lower + ii_upper) // 2
    solver = z3.Solver(ctx=ctx)
    ...
    if solver.check() == z3.sat:
        best_ii = ii_mid
        best_model = solver.model()
        ii_upper = ii_mid
    else:
        ii_lower = ii_mid + 1
```

4. 回算版本数（`:602-607`）：

```python
buffer_versions[id] = max(buffer_versions[id],
    ceil((latency + start_times[u] - start_times[v]) / best_ii))
```

这和第 2.3 节手算的公式是同一个。

5. 返回：

```text
(start_times, buffer_versions, best_ii)
```

### 7.2.3 C++ 侧拿到结果后

`auto_schedule.cc:1383-1436`：

```cpp
start_times = return_val.get<0>();
storage_versions = return_val.get<1>();
ii = return_val.get<2>();

int k = start_times[i] / ii;          // stage
// 物理时间 = start - stage*II
```

然后按物理时间排序写回 children。

---

## 7.3 A 半之三：PrepareMultiBuffer 的三种模式

有了 V，还要回答一个问题：**这块 buffer 由谁负责轮换？**

`MultiBufferInfo`（`multi_buffer.h:197`）：

```cpp
struct MultiBufferInfo {
  int counter_group_id;
  Var storage;
  int num_versions;                  // V
  std::vector<MultiBufferOwnerInfo> owners;
  Buffer counter;
  bool write_counter;
};
```

三种模式（`prepare_multi_buffer.cc:554-568`）：

### 模式 1：iteration（词法迭代）

- 条件：单 owner、下标仿射、guard 可证；
- 槽位时钟：直接数循环下标；
- 例子：

```text
for i:  buffer[i % 2]
```

### 模式 2：counter（物理计数器）

- 条件：多 owner，或下标非仿射；
- 槽位时钟：一个真实的 counter buffer；
- 例子：

```text
for i:  if cond:  buffer[counter % 2]; counter += 1
```

为什么需要它？
因为“第几次使用”不一定等于“循环下标”：
有条件分支时，有些迭代根本不写，词法下标会错位。

### 模式 3：write_counter

- 一次 owner 迭代里可能有多个写任务，但**只推进一次**；
- 用于“每轮只更新一次状态”的场景。

### counter 分组

兼容的 storage 可以共用一个 counter（`AssignCounterGroups`，`:708`）：

```text
storage A: V=2, owners=[loop0]
storage B: V=2, owners=[loop0]
→ 共用一个 counter_group_id
```

---

## 7.4 A 半之四：槽位下标

`materialize_multi_buffer.cc:252-265`：

```cpp
PrimExpr iteration =
    info.UsesCounter()
        ? BufferLoad(info.counter, {0})                 // 物理计数
        : CalculateIterationCount(info.owners.front().loop); // 词法下标

PrimExpr version = indexmod(iteration, V);
node->indices.insert(node->indices.begin(), version);
```

于是：

```text
buffer 变成 [V, ...]
第 e 次访问 → buffer[e % V, ...]
```

版本之间按 256 bit 对齐（`rewrite_buffer_version_layout.cc:51`），
避免不同版本落在同一个 cache line。

---

## 7.5 B 半之一：依赖怎么变成 SyncPoint

### 7.5.1 DepInfo

`dependency_analysis.h:56-68`：

```cpp
struct DepInfo {
  IRStructure *prod_node;
  IRStructure *cons_node;
  Optional<Var> storage;
  std::vector<DependencyTaskPair> task_pairs;
  int distance;   // 0 同迭代；-1 未解析跨迭代；>=1 手动多 buffer
  DependencyKind kind;  // kData / kOwnerExclusion
};
```

### 7.5.2 从 DepInfo 到 SyncPoint

`CollectSyncPoints`（`insert_sync.cc:1481`）对每条依赖 × 每对核心：

1. 决定 `num_versions`（`:1545-1590`）：

```cpp
int num_versions = 1;
if (within_owner) {
  num_versions = info->num_versions;
  flag_loop = enclosing_owner->loop;
  if (loop == enclosing_owner->loop && distance < 0)
    distance = info->num_versions;   // 未解析跨迭代 → 整环
}
```

2. 取插入站点（`:1620-1645`）：

```text
producer_site = (dep.prod_node, producer_task, at_end,   core, domain)
consumer_site = (dep.cons_node, consumer_task, at_begin, core, domain)
```

3. 建点（`:1651-1660`）：

```cpp
DepEdge edge(producer_site, consumer_site, distance, true);
sync_points.emplace_back(edge, dep.kind, num_versions, flag_loop);          // 普通
sync_points.emplace_back(edge, dep.kind, num_versions, counter_load,
                         owner_loop, counter_group_id);                     // counter
```

### 7.5.3 distance 的三种取值

| distance | 含义 | 同步行为 |
|---|---|---|
| 0 | 同迭代 | 本轮 set，本轮 wait |
| >=1 | 跨迭代（手动多 buffer） | 隔 distance 轮 |
| -1 | 未解析 | 若在 owner 内 → 提升为 V（整环）；否则按 1 轮处理 |

---

## 7.6 B 半之二：counter channel 签名

`AppendSyncPoint`（`insert_sync.cc:1338-1350`）：

```cpp
CounterSyncSignature signature =
    site_registry_.GetCounterSyncSignature(sync_point);
int ordinal = counter_channel_occurrences_[sync_point.flag_loop][signature]++;
sync_point.counter_channel.emplace(signature, ordinal);
```

签名（`:253-258, 506-513`）：

```text
(counter_group_id,
 src.core, src.pipe,
 dst.core, dst.pipe,
 num_versions,
 distance)
```

含义：

> 同一个 owner 下，同一组 (core, pipe, V, distance) 的第 n 条依赖，
> 走同一条逻辑通道。

这就是“多条依赖复用同一个同步 ID”的来源。

---

## 7.7 B 半之三：FlagAllocator 怎么分 ID

`FlagAllocator::Plan`（`insert_sync.cc:2652`）。

### 7.7.1 先按通道分组

`GroupCounterChannels`（`:2871-2896`）：相同 `CounterChannelKey` 的点只留一个代表。

### 7.7.2 再按域分配

`FlagDomain`（`:2904-2911`）：

```text
核内：  "<core>:<HardEvent(src.pipe, dst.pipe)>"
跨核：  "Cube-Vector-<banks>"
```

`HardEvent` 举例（`:902-918`）：

```text
MTE2 → M  变成  MTE2_MTE1
M    → MTE2 变成 MTE1_MTE2
```

### 7.7.3 跨核槽位

每个 AIV 有 **16 个槽**，Cube 侧用 `sid*16 + id` 寻址（`:2692`）。
源码里显式写的跨核 flag 先把槽占掉（`:2692-2724`）。

### 7.7.4 分配与复用

- 需要 `V` 个连续槽；
- 容量够 → 新分配；
- 不够 → 找生命周期不重叠的 allocation 复用（`:2775-2820`）；
- 上限（`:2919-2920`）：

```text
核内 8 槽
跨核每 AIV 16 槽
```

### 7.7.5 超出上限怎么办

`RewriteFlagToBuf`（`rewrite_flag_to_buf.cc`）：

- `kFlagSlotsPerPair = 8`（`:65`）
- `kMaxBufId = 32`（`:62`）

策略：

1. 能压进 8 槽 → 压缩；
2. 压不进 → 0/1 背包选块；
3. 还不行 → 溢到共享 `get_buf/rls_buf` 互斥池。

---

## 7.8 B 半之四：event id

`insert_sync.cc:3087-3096`：

```cpp
PrimExpr MakeFlagEventId(const PrimExpr &iteration, int num_versions, int base_id) {
  return num_versions == 1
             ? base_id
             : indexmod(iteration, num_versions) + base_id;
}
```

跨核再加 bank 偏移（`:3160-3180`）：

```text
Cube 侧：base + 16*sid
Vector 侧：base
```

---

## 7.9 B 半之五：物化 set/wait

`SyncMaterializer`（`insert_sync.cc:3129`）：

1. `InsertPlannedActions`：acquisition 协议；
2. `InsertSyncPoints`（`:3271`）：
   - 同核同 pipe → 隐式有序的跳过，否则插 barrier；
   - 普通 → 生产者尾部 set，消费者头部 wait；
3. `InsertBoundaryFlags`（`:3345`）：跨迭代的通道在 kernel 首尾各 seed/drain 一整轮 V 个槽。

`InsertKernelSync`（`:3383`）串起整条：

```text
ReadMultiBufferPlan
→ EpochDomainRegistry
→ SyncAnalyzer::Analyze
→ ValidateSyncPoints
→ FlagAllocator::Plan
→ SyncMaterializer::Run
```

---

## 7.10 端到端小例子：把第 1 章跑一遍

设定：

```text
load L=40, compute C=60, store S=30
II=60, V=2
load:    k=0, r=0
compute: k=0, r=40
store:   k=1, r=40
```

### 数据槽

```text
load i    → buffer[i % 2]
compute i → buffer[i % 2]
store i   → buffer[i % 2]
```

### flag 号

假设 load→compute 的 base = 0，compute→store 的 base = 2：

```text
load i    : set_flag(MTE2_MTE1, i%2 + 0)
compute i : wait_flag(MTE2_MTE1, i%2 + 0)
            set_flag(M_MTE3,   i%2 + 2)
store i   : wait_flag(M_MTE3,   i%2 + 2)
```

### 验证第 0、1、2 轮

```text
轮 0:
  load0    t=0    写 buffer[0], set flag 0
  comp0    t=40   等 flag 0, 读 buffer[0], set flag 2
  store0   t=100  等 flag 2, 读 buffer[0]

轮 1:
  load1    t=60   写 buffer[1], set flag 1
  comp1    t=100  等 flag 1, 读 buffer[1], set flag 3
  store1   t=160  等 flag 3, 读 buffer[1]

轮 2:
  load2    t=120  写 buffer[0], set flag 0
  comp2    t=160  等 flag 0, 读 buffer[0]
```

轮 2 的 load 在 t=120，而轮 0 的 comp 在 t=100 结束，
所以覆盖 buffer[0] 是安全的。✅

---

# 第 8 章 边界与坑

## 8.1 同步槽位只有 8 / 16 个

- 核内：8；
- 跨核：每 AIV 16。

超过后靠复用、压缩、溢出。
所以“同步 ID 不是无限的”是第一大限制。

## 8.2 显式跨核 flag 会占槽

源码里已经写死的 `CrossCoreSetFlag/WaitFlag`，其 ID 范围会被预留
（`ExplicitCrossCoreFlagCollector`，`insert_sync.cc:2602`）。

如果显式 ID 的范围无法用常数证明上界，直接报错：

```text
Ascend AutoSchedule cannot safely allocate cross-core flag IDs ...
```

## 8.3 AIV0 和 AIV1 之间不能直接同步

`ValidateSyncPoints`（`insert_sync.cc:1075-1090`）会直接报错：

```text
Ascend AutoSchedule does not support synchronization between AIV0 and AIV1
```

需要用不相交的存储区域，或经由 AIC 的数据依赖来排序。

## 8.4 求解失败会退化

`z3_scheduler.py:565-580`：找不到可行 II 时退化成串行，`V=1`。
不会崩，但性能会掉。

## 8.5 counter 模式的坑

- counter 是真实 buffer，要占空间；
- 多 owner 共用 counter 时，owner 必须完全一致；
- `write_counter` 要求“有写才推进”，写多了/写少了都会错位。

## 8.6 文章第 5 点在本仓没有直接对应

文章说：CV 间只有 16 个 4 bit 计数器，通过位宽打包 + 软件队列模拟，
把同步变量从 16 扩到 60。

本仓：

- 跨核仍是 16 槽；
- 溢出靠 `RewriteFlagToBuf` 压缩/溢到 `get_buf/rls_buf`；
- **没有看到 4 bit 打包，也没有看到“按释放顺序记录、按消耗顺序模拟等待”的软件队列**。

所以这一点要么在别的分支，要么是文章对未来工作的描述。

---

# 第 9 章 和微信文章逐条对照

| 文章技术点 | 本仓 | 结论 |
|---|---|---|
| `(k_i, r_i, b_m, O_ij)` 建模 | `z3_scheduler.py:442-522` | ✅ 完全对应 |
| Z3 + 二分 II | `z3_scheduler.py:425-560` | ✅ 完全对应 |
| 下界剪枝（团 / 自依赖） | `_period_lower_bound`，`:257-273` | ✅ 完全对应 |
| 存储复用与容量联合约束 | 负 distance + `memory_groups` | ✅ 完全对应 |
| 资源互斥（周期内 + 回绕） | `O_ij` + 两条 Implies | ✅ 完全对应 |
| 最小缓冲版本回算 | `:602-607` | ✅ 完全对应 |
| 指令重排（r 排序，同相位高 stage 先） | `auto_schedule.cc:1420-1436` | ✅ 对应 |
| 多 buffer 物化 + 索引改写 | `materialize_multi_buffer.cc` | ✅ 对应（取模/计数器） |
| 自动同步生成 | `insert_sync.cc` | ✅ 对应 |
| Prologue/Steady/Epilogue 展开 | `lower_scheduled_tir.cc:441-500` | ⚠️ 等价但实现不同：延长循环 + 平移下标，不复制循环体 |
| 计数器受限 16 → 60 | 未见 | ❌ 本仓无对应 |

## 9.1 一个容易忽略的差异：同步 ID 的语义

文章：

```text
变量 → ID → 物理 buffer（一一绑定，buffer 尺寸待求）
```

本仓：

```text
storage → V
epoch → 槽位 = e % V
epoch → flag = e % V + base
```

前者是“给每个变量分配一个固定地址”；
后者是“用同一个时钟取模，让地址和 flag 自动对齐”。

这解释了为什么本仓不需要“ID → buffer 尺寸”这一层求解。

---

# 第 10 章 FAQ / 常见误解

## Q1：II 是全局的吗？

不是。II 是**每个流水循环**各自的。
`z3_schedule_loop_python` 的输入是某个 ControlNode 的子节点列表，
每次只解一层。

## Q2：b 是用户指定还是求解器算？

两者都可以：

- `T.Persistent(num_stages=N)` 给上界 `Bmax`；
- `T.annotate_buffer_versions({buf: 2})` 固定某块 buffer 的版本数；
- 没指定时，求解器在 `[1, Bmax]` 里选。

## Q3：同步 ID 和 buffer 是一一对应吗？

不是。
同步 ID = `base + e % V`，buffer 槽 = `e % V`。
两者靠同一个 `e % V` 对齐，而不是靠 ID 绑定地址。

## Q4：只有 8 个核内 flag，够用吗？

够用的前提是复用：

- 生命周期不重叠的通道可以复用；
- 超了先压缩，再溢出到 `get_buf/rls_buf`。

## Q5：counter 模式什么时候用？

- 多 owner（两个不相交循环共用一块 buffer）；
- 下标非仿射（有条件分支、动态边界）；
- `write_counter`（每轮只更新一次状态）。

## Q6：为什么 AIV0 和 AIV1 不能直接同步？

因为硬件/同步原语不支持，代码里直接拒绝
（`insert_sync.cc:1075-1090`）。需要绕道 AIC 或不相交存储。

## Q7：求解失败会不会编译不过？

不会。会退化成串行（`V=1`），只是性能差。

---

# 附录 A 行号索引

## A.1 调度与版本

| 内容 | 文件 | 行 |
|---|---|---|
| Pass 顺序 | `tilelang/ascend/pipeline.py` | 116-125 |
| Z3 调用点 | `src/ascend/transform/auto_schedule.cc` | 935-937, 1383 |
| stage 恢复 / 物理时间 | 同上 | 1403-1436 |
| II 下界 | `tilelang/ascend/transform/z3_scheduler.py` | 257-273 |
| 循环求解器 | 同上 | 276-660 |
| k/r 变量 | 同上 | 442-448 |
| b 变量 + 容量 | 同上 | 461-469 |
| 数据/复用依赖 | 同上 | 479-486 |
| 资源顺序 | 同上 | 497-509 |
| owner 互斥 | 同上 | 513-522 |
| 版本回算 | 同上 | 602-607 |
| 退化串行 | 同上 | 565-580 |
| `MultiBufferInfo` | `auto_schedule/multi_buffer.h` | 197 |
| `ReadMultiBufferPlan` | 同上 | 384 |
| `EpochDomainRegistry` | 同上 | 497 |
| 计划构建 | `prepare_multi_buffer.cc` | 456 |
| 模式/counter 选择 | 同上 | 554-568 |
| counter 分组 | 同上 | 708 |
| 版本 buffer 创建 | `materialize_multi_buffer.cc` | 99 |
| 槽位下标 | 同上 | 252-265 |
| 物化入口 | 同上 | 534 |
| 版本对齐 | `rewrite_buffer_version_layout.cc` | 51 |
| 流水化（延长循环） | `lower_scheduled_tir.cc` | 441-500 |

## A.2 依赖与同步

| 内容 | 文件 | 行 |
|---|---|---|
| `DependencyKind` / `DepInfo` | `auto_schedule/dependency_analysis.h` | 46-68 |
| `AnalyzeDependencies` | `auto_schedule/dependency_analysis.cc` | 261 |
| `SyncInsertionSite` | `insert_sync.cc` | 84-207 |
| `CounterSyncSignature` | 同上 | 253-258 |
| `SyncPoint` | 同上 | 260-317 |
| `GetCounterSyncSignature` | 同上 | 506-513 |
| `AppendSyncPoint` | 同上 | 1338-1350 |
| `CollectSyncPoints` | 同上 | 1481 |
| `num_versions` 决策 | 同上 | 1545-1590 |
| `SyncPoint` 构造 | 同上 | 1651-1660 |
| `FlagAllocator` | 同上 | 2652 |
| 跨核 16 槽 | 同上 | 2692-2724 |
| `GroupCounterChannels` | 同上 | 2871-2896 |
| `FlagDomain` | 同上 | 2904-2911 |
| 8/16 上限 | 同上 | 2919-2920 |
| `MakeFlagEventId` | 同上 | 3087-3096 |
| `SyncMaterializer` | 同上 | 3129 |
| `InsertSyncPoints` | 同上 | 3271-3310 |
| `InsertBoundaryFlags` | 同上 | 3345-3375 |
| `InsertKernelSync` | 同上 | 3383 |
| `RewriteFlagToBuf` | `rewrite_flag_to_buf.cc` | 62, 65 |

---

# 附录 B 一页纸总结

```text
问题
  一条循环，三条 pipe，想让它们重叠，但：
  - 数据不能早算
  - buffer 不能覆盖
  - 同 pipe 不能撞车

模型
  S_i = k_i * II + r_i
  b_m = 存储版本数

三条约束
  数据：S_v + d*II >= S_u + L_u
  复用：S_w + b*II >= S_u + L_u，Σ b*size <= C
  资源：O_ij 决定先后，两条不等式含 +II 回绕

求解
  固定 II → 线性 → Z3 判可行 → 二分
  下界：max(iis)、资源团、自依赖
  失败：退化串行

落代码
  重排：按 r；同 r 高 stage 先
  流水：延长循环 + 平移下标
  多版本：buffer[V, ...]，下标 e % V
  同步：flag = e % V + base

本仓与文章
  k/r/b/O、二分、容量、回绕：完全一致
  同步 ID：文章一一绑定，本仓取模对齐
  第 5 点计数器 16→60：本仓未见
```
