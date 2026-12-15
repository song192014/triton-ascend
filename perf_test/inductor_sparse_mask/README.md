# 稀疏 Mask 的 Inductor 自验证

在目标机器上激活自己的 Ascend 环境，解压后进入脚本所在目录。先用一个小用例检查编译、精度和 profiler。目录可以任意移动。

```bash
python sparse_check.py --device 0 --stage fwd --csv smoke.csv
```

默认场景是 `block_diag_causal / 1000`。上面的命令分别运行基线、理论和优化前向。每组都会执行完整前向和反向，逐元素核对 Out、dQ、dK、dV，最后输出三行 PASS。若要测三个阶段，去掉 `--stage fwd`。输出文件需使用新文件名。

## 常用命令

```bash
# 指定 mask、长度、阶段和已有环境中的逻辑卡号
python sparse_check.py --mask in_block --seq 64000 --stage dq --device 0 --csv dq.csv

# 全部 24 个场景，四种 mask × 六种长度，每场景三组 × 三阶段
python sparse_check.py --all --device 0 --work-dir ./scratch --csv all.csv

# 仅测默认场景的基线和优化。峰值按本机 BF16 规格填写，下面的 378 仅为示例
python sparse_check.py --mode baseline optimized --peak-tflops 378 --csv two_groups.csv

# 可选：要求至少一次计时中所有目标 kernel 均有双 die 高频证据
python sparse_check.py --stage fwd --min-mhz 1600 --dies 0 1 --csv frequency.csv

python sparse_check.py --help
```

| 参数 | 默认值与范围 |
| --- | --- |
| --mask | block_diag_causal；也支持 in_block、bd_neighbor、bd_concat |
| --seq | 1000；还可选 4000、16000、32000、64000、128000，均为实际 token 数 |
| --all | 遍历上述 24 个组合。省略时采用 --mask 和 --seq |
| --mode | 默认 baseline theory optimized，可选其中一组或多组 |
| --stage | 默认 fwd dq dkdv，可选其中一个或多个 |
| --device | 默认为 0，表示当前进程可见的逻辑 NPU。若在外部只暴露一张物理卡，该进程通常使用 --device 0 |
| --csv | 默认为 sparse_results.csv，每完成一个场景写入结果。已有同名文件会报错 |
| --peak-tflops | 可选，目标设备的 BF16 峰值 TFLOP/s。省略时 MFU 留空，仍计算与理论组的比值 |
| --min-mhz、--dies | 频率门槛默认关闭。启用时按实际硬件提供 MHz 和 die 编号，默认 die 为 0、1 |
| --work-dir | 默认为系统临时目录。长序列请选容量充足、可写的磁盘；每个场景结束后释放该场景临时文件 |

## 比较口径

- 用例清单在 cases.json。固定 B=1、Q 头数 16、KV 头数 8、head dim 128、BF16、块大小 128、输入种子 23。每个场景在本机生成输入和完整 CPU FP32 稀疏参考，三组复用。Out 的 atol/rtol 均为 0.05，三个梯度均为 0.08。1K 和 4K 的参考还会与 CPU SDPA 交叉核对。
- baseline 关闭 Inductor FlexAttention 的 outer 选项；optimized 打开该选项，并检查实际前向编译产物中的 outer 调度。theory 从本机 Inductor 生成的对应阶段 kernel 构造特化版本，再编译、校验和计时。它是实测对照组。每组使用独立编译缓存；三个理论阶段分别编译，避免互相影响。
- 从 profiler 的设备时间统计 fwd、dQ、dKdV。dKdV 包含生成的归约（如有）及 dK 缩放，并核对缩放后的 dK 和 dV。每阶段预热 5 次、正式测 5 次，每次后间隔 250 ms，CSV 保存全部 5 次时延及中位数。多个阶段间有冷却等待。
- CSV 的 mfu_percent = 有效 GFLOPs × 100000 / (峰值 TFLOP/s × 中位时延 µs)。mfu_over_theory_percent = 100 × 同阶段理论时延 / 本组时延；仅在同一用例中测了理论组时填写。数值 90 表示 90%。PASS 表示本轮计算、精度、采样及已启用的频率条件通过。性能比值按实测输出。
- 默认直接采样，不做设备频率相位对齐。启用 --min-mhz 后，从 profiler 数据库按每个真实 kernel 的时间窗读取 AICORE_FREQ。5 次中至少有一次，每个组成 kernel 在指定的每个 die 上都要有采样，且窗内读数全部达标。缺少采样的组会写出 FREQ_MISS 并以非零状态结束。短 kernel 尤其容易错过频率点。与历史 Excel 对比时记录硬件、软件版本、峰值、卡上负载及采样方式。

## 环境和运行边界

需要 Linux、可用的 Ascend NPU、NumPy，以及相互配套的 torch、torch_npu、Triton-Ascend、NPU IR 和 CANN。使用当前解释器和本机已安装的编译器、profiler；脚本不下载或安装依赖。运行命令从普通终端执行，使用常规 Python 模式。全量和长序列会生成完整输入、CPU 参考、编译缓存及设备 profile，耗时和空间随场景增加。

三组对比沿用 TorchNPU 2.13 的 FlexAttention 配置、Triton autotuner、生成模板和 profiler 格式。其他版本若缺少相应接口或模板结构已改变，保留终端首条异常并核对版本。可先运行 --mode baseline 判断基线路径。程序会输出实际 Python、torch、torch_npu 路径和版本。需要留日志时可执行：

```bash
set -o pipefail
python sparse_check.py --stage fwd --csv smoke2.csv 2>&1 | tee smoke2.log
```
