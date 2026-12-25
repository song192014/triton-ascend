# KDA intra 单算子 bench / capture

用于 `chunk_kda_fwd_kernel_intra_safe_gate_fused` 的性能测试与仿真输入捕获。
两个文件需放在 **triton-ascend-kernels 仓根目录** 的 `kda_intra_standalone/` 下
（仓根需有 `tests/`、`src/`、`triton_ascend_kernels/`）。

| 文件 | 作用 |
|---|---|
| `capture_intra_args.py` | pytest 插件（`-p capture_intra_args`）：在目标 kernel 真正下发前把 q/k/g/beta/rstd/标量参数/grid 拷到 CPU 存成 `.pt`，并在 kernel 跑完后捕获 Aqk/Akk 作为数值参考 |
| `bench_kda_intra_fused.py` | 独立 bench：从 `.pt` 恢复输入，只测目标 kernel；可选 `--check` 对数值、`--profile` 出 `kernel_details.csv` |

## 使用流程

在 triton-ascend-kernels 仓根目录执行。

### 1. 先跑原始 perf 用例，获取性能数据

```bash
pytest "tests/attention/test_kda_perf.py::test_chunk_kda_perf" -k "T16384"
```

### 2. 跑 capture，捕获仿真所需输入

```bash
PYTHONPATH=kda_intra_standalone \
INTRA_DUMP=/home/y00653919/intra_bench_data/intra_kernel_inputs.pt \
pytest "tests/attention/test_kda_perf.py::test_chunk_kda_perf" -k "T16384" \
    -p capture_intra_args
```

`INTRA_DUMP` 为输出 `.pt` 路径，省略时默认
`/home/y00653919/intra_bench_data/intra_kernel_inputs.pt`。
成功后会打印 `[capture_intra_args] captured pre-run inputs -> ...` 以及各 tensor 形状。

### 3. 跑独立 bench / 仿真

```bash
# 数值校验（与第 2 步捕获的 Aqk/Akk 比较）
python kda_intra_standalone/bench_kda_intra_fused.py --check

# 计时
python kda_intra_standalone/bench_kda_intra_fused.py --iters 50

# 采集 profile（产出 kernel_details.csv）
python kda_intra_standalone/bench_kda_intra_fused.py --iters 50 --profile /tmp/opencode/intra_profile
```

默认读取 `/home/y00653919/intra_bench_data/intra_kernel_inputs.pt`；若 capture 时改过
`INTRA_DUMP`，bench 用 `--inputs <path>` 指定同一个文件。

## 常用选项

- `--check`：一次真实下发后对比 Aqk/Akk；参考值本身可能含 NaN，脚本分别比较 NaN mask 和有限元素。
- `--verify-first`（默认开）：profile 整个 setup+launch，断言目标 kernel 是 NPU 上第一个执行的 AI-core kernel；`--no-verify-first` 可关闭。
- `--opt K=V`：追加 kernel 启动参数，可重复，例如 `--opt enable_preload=True`。
- `--warmup` / `--iters`：默认 10 / 50。

## 备注

- 数据依赖：第 2 步产出的 `.pt` 是第 3 步的输入；没有该文件时 bench 会提示先跑 capture。
- `--profile` 输出目录下按时间取最新的 `kernel_details.csv`，按 `Name` 聚合各 kernel 的 count/mean/sum（us）。
