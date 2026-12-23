# DeepSeek-V4.1-Flash FP8 GEMM 优化（gfx942 / MI325X，SGLang a512ebfa26）

## 分支用途与保存状态（2026-12-23）

`dsv41-flash-gfx942-fp8-gemm` 是 gfx942 FP8 GEMM 的专项开发与调参留档分支，不是当前部署推荐分支，也不表示已合入上游。
本次归档将原先仅保存在本地工作区的 TP4 / TP4+attn-DP4 调参脚本、6 份配置和 12 份原始结果纳入版本控制，避免容器清理后丢失。

- 新增 TP4 数据是历史单卡 kernel 调参记录，计时使用固定输入、允许缓存复用；软件版本及当时运行时代码提交未完整记录。
- 归档整理时仅验证脚本语法、模拟任务成功/失败处理、结果到配置的再生成一致性；未重跑 GPU 调参、模型精度或 TP4 端到端性能测试。
- 下文已有端到端/精度数据属于原先注明的测试设置，不能当作新增 TP4 配置的验证结果。使用这些配置部署前，应在目标环境重新验证。
- `configs_tp4/` 是 benchmark 留档，不会由本次提交自动安装到运行时配置目录；本次归档不包含 `/opt/sglang` 中其他未提交的运行时代码。

## 根因
- 模型权重为 `weight_block_size=[32,32]`、ue8m0 scale；`dispatch_w8a8_block_fp8_linear` 对非 128 block 一律走 SGLang Triton kernel（AITER/CK 不参与）。
- 配置文件名含 `N,K,device_name,block_shape`，镜像中 MI325X 只有 DeepSeek-V3 形状（hidden 7168、block [128,128]），本模型 6 个形状全部回退默认配置（64x32x32 tile）。
- kernel 要求 BLOCK_SIZE_K 整除 32 且 HIP 无 split-K：decode M=8 时 N=1792 只有 56 个 workgroup，各串行 160 次 K 循环。
- 激活量化 kernel 每个程序只处理 1 个 32 元素 group，prefill 时被调度开销主导。

## 改动（相对 `a512ebfa26`）
| 改动 | 默认 | 说明 |
|---|---|---|
| 6 个调参 JSON（block_shape=[32, 32]） | 生效 | decode M≤48 部分形状选 split-K 配置 |
| `gemm/fp8_kernel.py`：HIP（非 gfx1250）允许 split-K kernel | 生效 | 仅配置含 SPLIT_K>1 时触发，原有 JSON 无该字段，不影响其他模型 |
| `quantization/fp8_kernel.py`：多 group 量化 kernel | 生效 | 与原 kernel 逐位一致；`SGLANG_OPT_HIP_MULTI_GROUP_QUANT=0` 关闭 |
| `fp8.py`：BF16 权重缓存扩展到 fnuz GPU | **需开启** `SGLANG_OPT_HIP_BLOCK_FP8_BF16=1` | M≥64 走 BF16 hipBLASLt；额外占一份 BF16 权重显存；开启时拒绝在线更新权重，报错提示对应的 HIP 变量 |

## 结果（单卡，HIP Graph 计时，含激活量化；`logs/verify_before_after.log`）
decode M=8：1792x5120 83.5→9.9 µs，576x5120 83.6→8.3，25600x6144 175.5→53.8，4096x1280 23.9→8.3，5120x1024 20.9→9.2，5120x288 9.5→5.5。
prefill M=8192（开 BF16 缓存）：6.2–7.6x（5120x288 为 3.5x）。全部形状正确性校验通过（相对误差 ~3e-3，为 BF16 输出舍入）。

## 目录约定与运行
| 目录 | 用途 |
|---|---|
| 开发 worktree（如 `/root/workspace/sglang_fp8_dev`，检出本分支） | 唯一修改、提交的地方（代码与本目录脚本）；A/B 脚本从这里运行 |
| `/opt/sglang`（源码安装，运行用） | 只由 A/B 脚本切换版本（`git checkout --detach`）：base=`a512ebfa26`，opt=本分支 |
| `/root/workspace/fp8_gemm_tune`（`OUT_ROOT`） | 测试输出与数据（服务日志、结果、GSM8K 数据集），不进 git |

A/B 脚本会切换 `/opt/sglang` 的版本，而 `a512ebfa26` 中没有本目录，因此**不能在 `/opt/sglang` 里运行这些脚本**；`/opt/sglang` 有未提交改动时脚本拒绝运行，结束或中断后切回本分支。

### 调参与单卡校验
```bash
bash run_all.sh                                  # 调参（8 卡约 8 分钟），写 results/
python3 -I gen_configs.py results configs        # 生成 JSON，复制到 python/sglang/kernels/ops/gemm/configs/
python3 -I verify_sglang_path.py; python3 -I verify_quant.py   # 单卡正确性 + 前后对比
```

### TP4 / TP4+attn-DP4 补充调参

`run_tp4.sh` 补齐下列 6 个 `(N, K)` 形状；这是单卡 kernel 调参，脚本本身不启动 TP/DP 服务。

| 适用配置 | 层 | `(N, K)` |
|---|---|---|
| TP4+attn-DP4（attention TP=1） | wq_b / wo_b | `(32768, 1280)` / `(5120, 8192)` |
| 纯 TP4（attention TP=4） | wq_b / wo_b | `(8192, 1280)` / `(5120, 2048)` |
| 两者共用（共享专家按 TP4 切分） | gate/up / down | `(1152, 5120)` / `(5120, 576)` |

Replicated 的 wqkv_a `(1792, 5120)`、indexer wq_b `(4096, 1280)`、Engram wkv `(25600, 6144)` 复用已有 TP8 结果，不重复调参。

- 环境：需要 8 张空闲的 MI325X（gfx942）、可用的 `rocm-smi`，以及安装了本分支对应 kernel API 的 SGLang、PyTorch/ROCm、Triton；不是只检出 benchmark 脚本即可运行。存档 JSON 记录了设备名，但未记录软件版本和运行时代码提交，不能据此声称版本级严格复现。
- 调度：6 个 decode 任务分别使用 GPU 0–5；prefill 分两组，每组 3 个形状顺序执行，使用 GPU 6/7。任一任务失败，等待其余任务结束后非零退出，不生成配置，也不打印 `ALL_DONE`。
- decode 默认 M：`1,2,4,8,16,24,32,48,64,96,128,192,256`；prefill 默认 M：`64,128,256,512,1024,2048,4096,8192,16384`。扩大 decode 网格是为了覆盖 attn-DP token 汇总及 speculative verify 的较大 batch；实际 M 取决于运行时 batching。

从本目录执行（会覆盖指定输出目录中的同名结果；保留存档时使用新的 `OUT`）：

```bash
bash run_tp4.sh
OUT=/root/scratch/tp4-retune/results LOGS=/root/scratch/tp4-retune/logs bash run_tp4.sh
DECODE_MS=1,8,32,64,128,256 bash run_tp4.sh
python3 -I gen_configs.py results_tp4 configs_tp4
```

`OUT`、`LOGS` 可自定义；生成的配置仍写入本目录的 `configs_tp4/`。`results_tp4/` 存档 12 份结果（6 个形状各 decode/prefill 一份），`configs_tp4/` 存档 6 份配置，每份覆盖合并后的 19 个 M。
生成器只选择 `ok=true` 的 `orig` / `hopper` 候选，排除未接入运行时的 `dq`；decode/prefill 的 M 重叠时选择计时更快者。配置不会自动安装到运行时，需人工确认后复制到目标 SGLang 的 `python/sglang/kernels/ops/gemm/configs/`。

**计时与结论边界：** `graph_time_us` 对固定输入捕获多次调用，预热后回放 5 次取单次耗时中位数；不刷新 L2，也不轮换输入，因此属于固定输入、可复用缓存的测量，而非 cold-L2 测量（工作集大时也不保证全部驻留 L2）。计时包含 split-K 的归约，但不包含计时前完成的激活量化、TP/DP 通信或服务调度。
这些存档用于保留该测量条件下的配置选择依据，不能直接推出 cold-L2 排名或端到端 TPOT/TTFT 收益；本节不新增 TP4 端到端或模型精度结论。

### 两种性能测试（互相独立，共用 `common.sh` 的版本切换与启停服务）
| 用法 | 入口 | 默认内容 | 时长 | 输出（`$OUT_ROOT/...`） |
|---|---|---|---|---|
| **常规对比测试**：做完优化后看前后差异 | `e2e_ab.sh` | base / opt / opt_bf16，5 个代表场景，每场景 32 请求，opt_bf16 上抓 trace | 约 1 小时 | `e2e/<时间>/compare.md`（对比表） |
| **全量性能测试**：出完整性能表 | `full_matrix.sh` | 只测 opt_bf16，36 场景（32K/64K/128K × 512/1K/2K × cache 0/30/60/90%），每场景 64 请求 | 约 2.5 小时/变体 | `full/<时间>/matrix_<变体>_summary.{md,csv}` |

```bash
bash e2e_ab.sh                                                  # 常规对比
VARIANTS="base opt_bf16" N=64 SCENARIOS="131072/512,1024/0,0.3" bash e2e_ab.sh
bash full_matrix.sh                                             # 全量，只测 opt_bf16
VARIANTS="base opt_bf16" bash full_matrix.sh                    # 全量 + 原版对照（约 6 小时），另出 compare.md
OUT=<已有 full 输出目录> bash full_matrix.sh                     # 中断后续跑，已完成场景跳过
PREFILL_COL=1 bash full_matrix.sh                               # 汇总表加“实际 prefill tok/s”列
python3 -I compare_variants.py <输出目录> res|matrix             # 手动生成对比表
```
- `SCENARIOS`：空格分隔的若干组 `ISL/OSL/CACHE`，组内逗号列多个值取笛卡尔积，同组共用一次长度预热。
- 变体：`base`=`a512ebfa26`，`opt`=本分支，`opt_bf16`=本分支 + `SGLANG_OPT_HIP_BLOCK_FP8_BF16=1`。

### 精度对比测试
```bash
bash acc/acc_ab.sh                               # 每变体：logprob 探针 ×2、GSM8K 1319 题、MGSM-en 250 题（约 20 分钟/变体）
GSM_ONLY=1 GSM_REPEATS=3 bash acc/acc_ab.sh      # 只重复 GSM8K，估计运行间波动；GSM_NUM 可限制题数
```
- 基础提交 `a512ebfa26` 位于 AFDEAPAC/sglang 的 `dsv4.1-flash-ptpc-20261116` 分支；A/B 的 base 按提交号检出，不随该分支移动。
- 依赖容器内路径：`/root/workspace/bench`（服务启动脚本 `launch_server_vllm_like.sh`、`sanity.sh`、压测数据集，**未包含在本仓库**）、
  `/opt/sglang`、`/models/DeepSeek-V4.1-Flash`、`$GSM8K_DATA`（默认 `$OUT_ROOT/acc/data/gsm8k_test.jsonl`，来自 openai/grade-school-math）。
- `results/`：调参原始结果、`e2e_summary.json`（端到端指标）、`acc_summary.json`、`logprob_compare.md`、`gsm8k_flips.md`；
  `logs/`：调参与单卡校验表格。服务日志、trace、原始 probe/GSM8K 输出未上传。
- 环境变量 `SGLANG_OPT_HIP_MULTI_GROUP_QUANT` 在实测时名为 `SGLANG_HIP_MULTI_GROUP_QUANT`，按 env-var 规范（第二段需为动词类别）改名，行为不变。
`block32_dq_kernel.py`（寄存器内反量化 + BF16 dot）在调参中未胜出，未接入。

## 部署配置说明
cookbook（`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`）的 AMD 部分只有 MI355X（gfx950）配方，没有 gfx942/MI325X。
本文测试用 TP8+EP8、`--chunked-prefill-size 8192`、mixed chunk；最接近的 MI355X 配方为 `--ep-size 1`（TP MoE）、`--chunked-prefill-size 16384`、
`ROCM_QUICK_REDUCE_QUANTIZATION=INT8` 等，二者结果不可直接对比。

## 端到端 A/B（`launch_server_vllm_like.sh`，并发 8，每场景 32 请求）
base = 移走调参 JSON + `SGLANG_OPT_HIP_MULTI_GROUP_QUANT=0`（等价原代码路径）；opt = 补丁默认；opt_bf16 = opt + `SGLANG_OPT_HIP_BLOCK_FP8_BF16=1`。

| 场景 | TPOT mean ms（base / opt / opt_bf16） | TTFT P90 s（同上） | Output tok/s（同上） |
|---|---|---|---|
| 32K/512 0% | 32.4 / 19.0 / 17.8 | 6.77 / 4.19 / 3.73 | 203 / 336 / 361 |
| 64K/512 0% | 48.6 / 29.8 / 27.4 | 13.3 / 8.49 / 7.40 | 131 / 208 / 227 |
| 128K/512 0% | 86.8 / 56.9 / 52.0 | 27.7 / 18.1 / 16.0 | 71 / 107 / 117 |
| 128K/512 30% | 66.6 / 42.8 / 39.8 | 20.2 / 13.3 / 11.8 | 93 / 141 / 154 |
| 128K/1K 0% | 53.0 / 33.8 / 31.4 | 27.7 / 18.1 / 16.0 | 122 / 186 / 202 |

- 三个变体 sanity 均 4/4，所有场景 32/32 成功；opt_bf16 每卡多占 3.7 GB（96.08→99.78 GB）。
- 新 trace `bench/traces/dsv41_64k_out2048_c0.3_20261203_022840`：decode block-FP8 GEMM 20 步 201.7→30.7 ms；
  剔除 allreduce 等待（>200 µs 的离群调用）后每步 GPU 时间约 21.3→13.6 ms；该次 TPOT 14.2 ms（12/02 为 24.0 ms）。
- 128K/512 0% TPOT mean 52 ms 仍略超 50 ms。

## 精度 A/B（`acc/`，同一 `launch_server_vllm_like.sh`，greedy）
评测工具：GSM8K 用 `sglang.test.few_shot_gsm8k`（5-shot，/generate），MGSM-en 用 `sglang.test.run_eval`（chat API，max_tokens 2048，temperature 0）。
二者在本仓库已标记为 deprecated（推荐 `sgl-eval`）；三个变体使用同一工具与设置，A/B 结论有效，但分数不可与 sgl-eval 或模型卡数值直接比较。
| 指标 | base | opt | opt_bf16 |
|---|---|---|---|
| GSM8K 1319 题 5-shot（各次） | 89.8 / 89.8 / 90.8 / 90.7 / 90.1 | 91.7 / 90.5 / 90.1 / 91.3 | 88.9 / 90.4 / 89.8 / 90.3 |
| GSM8K 均值 ± sd | 90.24 ± 0.48 | 90.90 ± 0.73 | 89.85 ± 0.69 |
| 相对 base | — | +0.66（t=1.6，不显著） | −0.39（t=−1.0，不显著） |
| MGSM-en 250 题 | 97.6 | 98.0 | 97.6 |
| logprob 偏差（vs base；base 自身两次 0.202） | — | 0.201 | 0.200–0.201 |
| 平均 input logprob（46 万 token，各次范围） | −1.1932 / −1.1944 | −1.1927 / −1.1946 | −1.1927 / −1.1932 |

- 结论：补丁引入的数值偏差在 logprob 层面不可区分于运行噪声；GSM8K/MGSM 无显著变化。
- 发现：**原版服务自身非确定性很大**——同一 prompt 串行请求、清空 cache，两次运行逐 token logprob 平均差 0.2、
  GSM8K 约 7% 题目对错翻转、单次准确率波动约 ±0.5–0.7 点。与本补丁无关，原因待查（候选：稀疏注意力/indexer/MoE 的非确定性 kernel）。
