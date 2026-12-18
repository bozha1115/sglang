## DeepSeek-V4.1-Flash 1P1D MoRI (RDMA) 部署与对比测试指南

本指南基于 [dsv4.1-flash-evaluation-guide.md](./dsv4.1-flash-evaluation-guide.md) 编写，**仅补充 MoRI RDMA 传输后端相关的部署、启动与抽样对比步骤**。基础容器环境、模型下载、数据集生成（`.corpus_ids.json` 与 `data/`）及精度/SLO 判定标准请直接沿用原指南。

所有命令默认在 `sglang/evaluation` 目录下执行。

---

### 1. 前置条件与环境准备（P / D 两端节点）

当前 `/opt/sglang` 已内置 `mori` 传输后端（`TransferBackend.MORI`，底层使用 **`mori-io`** RDMA 引擎，不涉及 `mori-shmem` / `mori-cco`），基础评测镜像默认未安装 `mori` Python 包。在 **Prefill 和 Decode 两个容器内**分别完成以下准备：

1. **源码编译并安装 `mori`（匹配 ROCm 10.0.0 与 `gfx942`，在独立目录编译）**
   ```bash
   apt-get update && apt-get install -y --no-install-recommends libpci-dev

   rm -rf /root/workspace/mori
   git clone https://github.com/ROCm/mori.git /root/workspace/mori
   cd /root/workspace/mori
   git checkout f39fa765e897c95995957d0518908cc982a88fc2
   git submodule update --init --recursive

   export ROCM_HOME=/opt/rocm ROCM_PATH=/opt/rocm MORI_GPU_ARCHS=gfx942
   ROCM_SYSDEPS="${ROCM_HOME}/lib/rocm_sysdeps"
   export PATH="${ROCM_HOME}/bin:${PATH}"
   export CMAKE_PREFIX_PATH="${ROCM_SYSDEPS}/lib/cmake:${ROCM_SYSDEPS}:${ROCM_HOME}/lib/cmake:${ROCM_HOME}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
   export CPATH="${ROCM_SYSDEPS}/include${CPATH:+:${CPATH}}"
   export LIBRARY_PATH="${ROCM_SYSDEPS}/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}"
   echo "${ROCM_SYSDEPS}/lib" > /etc/ld.so.conf.d/rocm-sysdeps.conf
   python3 -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))' > /etc/ld.so.conf.d/torch.conf
   ldconfig

   mkdir -p /root/workspace/mori/dist
   python3 -m pip wheel --no-build-isolation --no-deps -w /root/workspace/mori/dist .
   python3 -m pip install --no-deps --force-reinstall /root/workspace/mori/dist/amd_mori-*.whl

   # 验证导入
   python3 -c "from mori.io import IOEngine, BackendType; print('mori ok')"
   ```
   安装通过后建议 `docker commit` 固化镜像，避免后续重装。

2. **检查 ACTIVE RDMA 设备与 RoCEv2 GID Index**
   ```bash
   # 列出所有 ACTIVE 的 Broadcom RoCE 设备（排除 DOWN 端口，如 bnxt_re6）
   for d in /sys/class/infiniband/bnxt_re*; do
     [ -e "$d" ] || continue
     printf "%s: %s\n" "$(basename "$d")" "$(cat "$d/ports/1/state" 2>/dev/null)"
   done

   # 确认 RoCEv2 可路由 GID（例如 GID 3 为可路由 ULA RoCE v2）
   for f in /sys/class/infiniband/bnxt_re0/ports/1/gids/*; do
     v=$(cat "$f")
     [ "$v" != "0000:0000:0000:0000:0000:0000:0000:0000" ] && \
       echo "$(basename "$f"): $v ($(cat /sys/class/infiniband/bnxt_re0/ports/1/gid_attrs/types/$(basename "$f") 2>/dev/null))"
   done
   ```
   > **注意**：MoRI 按 GID 子网做 NIC↔NIC 配对，切勿把 `DOWN` 状态的口或不同网卡族（如 `mlx5_*`）混传入 `--disaggregation-ib-device`。

3. **（可选）单机 MoRI-IO 独立冒烟验证**
   在未启动大模型服务、GPU 空闲时，可用 MoRI 自带示例验证底层 RDMA 环回传输：
   ```bash
   # 多 Rail 拓扑下每张 bnxt_re 处于不同 /64 子网，单机环回测试需指定单张网卡，
   # 否则 initiator/target 落到不同子网会报 status=12 (transport retry counter exceeded)
   MORI_APP_LOG_LEVEL=INFO MORI_RDMA_DEVICES=bnxt_re0 MORI_IB_GID_INDEX=3 \
     python3 -u /root/workspace/mori/examples/io/example.py
   ```
   看到 `basic`、`batch`、`session batch` 三行 status 输出且退出码为 0 即表示底层 RDMA 正常。

---

### 2. 启动 1P1D MoRI 服务

新增包装脚本 [launch_pd_mori_flash.sh](./launch_pd_mori_flash.sh) 复用 [launch_server_flash.sh](./launch_server_flash.sh)，保证全部模型、AITER 和 `gfx942` 算子环境变量与 Mooncake 基线完全一致，仅切换传输后端和 RDMA 环境变量（移除 `MC_*` / `SGLANG_DISAGG_STAGING_BUFFER`，设置 `MORI_IB_GID_INDEX=3`、`MORI_GPU_ARCHS=gfx942` 与 1800s 超时）。

#### 2.1 先做 Dry-Run 检查（不占用 GPU）
```bash
SGLANG_LAUNCHER_DRY_RUN=1 ROLE=prefill ./launch_pd_mori_flash.sh
SGLANG_LAUNCHER_DRY_RUN=1 ROLE=decode  ./launch_pd_mori_flash.sh
```

#### 2.2 启动 Prefill 节点（Node P）
```bash
mkdir -p logs results
# 默认 IB_DEVICES=auto 自动启用本节点所有 ACTIVE 的 bnxt_re* 网卡（自动跳过 DOWN 端口）
# 如有多网卡，建议同时传 DATA_IP=<P数据面IP> DATA_NIC=<P数据面网卡名>
ROLE=prefill IB_DEVICES=auto MORI_IB_GID_INDEX=3 \
  ./launch_pd_mori_flash.sh > logs/server_prefill_mori.log 2>&1 &

until curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; do sleep 10; done
grep "The server is fired up and ready to roll" logs/server_prefill_mori.log
```

#### 2.3 启动 Decode 节点（Node D）
```bash
mkdir -p logs results
ROLE=decode IB_DEVICES=auto MORI_IB_GID_INDEX=3 \
  ./launch_pd_mori_flash.sh > logs/server_decode_mori.log 2>&1 &

until curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; do sleep 10; done
grep "The server is fired up and ready to roll" logs/server_decode_mori.log
```

#### 2.4 启动 PD Router（在 Prefill 节点，沿用现有 Router 配置）
```bash
python3 -m sglang_router.launch_router --pd-disaggregation \
  --prefill http://<PREFILL_HOST>:30000 8998 \
  --decode  http://<DECODE_HOST>:30000 \
  --policy cache_aware \
  --host 0.0.0.0 --port 8000 > logs/router_mori.log 2>&1 &

until curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null; do sleep 5; done
grep "Activated" logs/router_mori.log
```

> **多网卡端口对齐提示**：MoRI 按 GID 子网做 NIC↔NIC 配对。默认 `IB_DEVICES=auto` 会把节点上所有 `ACTIVE` 的同族网卡（如本集群的 8 张 `bnxt_re*`）全部用起来；若 P 和 D 节点的 DOWN 端口位置不一致，请手动传入两端共同 `ACTIVE` 的设备交集（例如 `IB_DEVICES=bnxt_re0,bnxt_re1,...`）；如需与双口 Mooncake 做严格同口径对照，也可显式指定 `IB_DEVICES=bnxt_re0,bnxt_re1`。

---

### 3. 跨机 MoRI RDMA 传输与精度门禁验证

#### 3.1 验证跨机 RDMA KV 传输生效
发送端到端请求前后读取所有 ACTIVE 的 Broadcom `bnxt_re` 硬件计数器（注：`bnxt_re` 需查看 `hw_counters/tx_bytes`，标准 `counters/port_xmit_data` 可能保持为 0）：

```bash
# 请求前记录所有 ACTIVE 网卡的 RDMA 发送计数
for d in /sys/class/infiniband/bnxt_re*; do
  [[ "$(cat "$d/ports/1/state" 2>/dev/null)" == *ACTIVE* ]] || continue
  echo "$(basename "$d") BEFORE: $(cat "$d/ports/1/hw_counters/tx_bytes")"
done

# 发送一条测试请求
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"/models/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"Briefly explain RDMA."}],"max_tokens":64,"temperature":0}' | head -c 300; echo

# 请求后再次检查（应看到各 ACTIVE 网卡 tx_bytes 同步增长）
for d in /sys/class/infiniband/bnxt_re*; do
  [[ "$(cat "$d/ports/1/state" 2>/dev/null)" == *ACTIVE* ]] || continue
  echo "$(basename "$d") AFTER:  $(cat "$d/ports/1/hw_counters/tx_bytes")"
done
```

如需确认进程未加载 Mooncake 动态库，可在 Prefill 节点检查：
```bash
PID=$(pgrep -f "disaggregation-transfer-backend mori" | head -n 1)
grep -iE "mooncake|mori" /proc/$PID/maps | awk '{print $6}' | sort -u
```

#### 3.2 精度门禁验证（通过 Router 端口 8000）
与原指南第 5 节判定标准一致（Needle `9/9`），验证跨机 MoRI RDMA KV 传输无数值/截断异常：

```bash
MODEL=/models/DeepSeek-V4.1-Flash
URL=http://127.0.0.1:8000 python3 -I needle_check.py pd_mori_needle $MODEL .corpus_ids.json
# 注：correctness_check.py 通过 PD Router 运行时会完成 48 题贪心生成（输出 *_gen.json），
# 其第二步 score() 的 input_top_logprobs 复核在 PD Router 模式下不支持
URL=http://127.0.0.1:8000 TOKENIZER_MODEL=$MODEL python3 -I correctness_check.py pd_mori_check
```

---

### 4. 抽样性能对比测试（MoRI vs Mooncake）

复用同一批 `data/` 与 `.corpus_ids.json`，使用 [run_pd_mori_sample.sh](./run_pd_mori_sample.sh) 执行 9 组代表性抽样（覆盖 32K/64K/128K KV 传输、前缀缓存、高并发与 Scenario 2 业务 SLO），脚本结束后会自动调用 [compare_pd_backends.py](./compare_pd_backends.py) 生成与 Mooncake 基线的并排对比表：

```bash
PORT=8000 ./run_pd_mori_sample.sh
```

主要输出文件：
- 原始结果：`results/pd_mori_matrix_sample.jsonl`、`results/pd_mori_conc_sample.jsonl`、`pd_split/results/scen1_e2e_pd_mori_sample.jsonl`
- 并排对比表（Markdown + CSV）：
  - `results/compare_matrix_mooncake_vs_mori.md` / `.csv`
  - `results/compare_conc_mooncake_vs_mori.md` / `.csv`
  - `results/compare_scen2_mooncake_vs_mori.md` / `.csv`

如需手动对比任意两份结果文件（例如多口扩展组 `TAG_SUFFIX=mori_8nic`）：
```bash
python3 compare_pd_backends.py \
  --base results/pd_flash_matrix.jsonl --base-name Mooncake \
  --cand results/pd_mori_8nic_matrix_sample.jsonl --cand-name MoRI-8NIC \
  --out results/compare_matrix_mooncake_vs_mori_8nic
```

#### 4.2（可选）高频离散小块 KV 传输专项抽样对比
原评测指南以 20K–128K 长上下文为主；如需专门对比高 QPS、短输入、小增量与无 `/flush_cache` 碎片化 KV 场景下 MoRI 与 Mooncake 的差异，可在两端分别执行 [run_pd_small_kv_sample.sh](./run_pd_small_kv_sample.sh)（共 8 组，单端约 10–15 分钟，缺失基线数据时自动跳过对比并正常退出）：

```bash
# MoRI 侧运行：
PORT=8000 BACKEND_TAG=mori ./run_pd_small_kv_sample.sh

# Mooncake 侧同口径运行（可选）：
PORT=8000 BACKEND_TAG=mooncake ./run_pd_small_kv_sample.sh
```

两端都运行后会自动输出 `results/compare_small_kv_mooncake_vs_mori.md` / `.csv`。

#### 4.3（可选）真实闭环多轮对话抽样对比
如需模拟“上一轮输出真实拼接到下一轮输入、按会话逐轮递增”的多轮对话场景（支持 `--preset light|standard|stress|all`，三档分别为 `64×6` / `128×8` / `256×10`，全部三档单端约 6–8 分钟），可在两端分别执行 [bench_pd_multiturn.py](./bench_pd_multiturn.py)：

```bash
# MoRI 侧一键跑完三档：
python3 bench_pd_multiturn.py --port 8000 --preset all --backend-tag mori_8nic_replay

# Mooncake 侧一键跑完三档并自动对比（基线不存在时自动跳过并正常退出）：
python3 bench_pd_multiturn.py --port 8000 --preset all --backend-tag mooncake_8nic_replay \
  --compare-base results/pd_mori_8nic_replay_multiturn.jsonl --base-name MoRI-8NIC
```

---

### 5. MoRI 专项排查与调优参数速查

| 场景 | 建议环境变量 | 默认值 | 说明 |
|---|---|---|---|
| 首次建链排查 | `MORI_APP_LOG_LEVEL=INFO` | — | 打印底层 RDMA 建链与设备选择日志 |
| 单机 TP8 启动 NCCL 卡住 | `NCCL_IB_DISABLE=1` | 未设置 | 单机内走 XGMI、跨机仅 KV 走 MoRI 时可开启 |
| 调整 RDMA 并发度 | `SGLANG_MORI_QP_PER_TRANSFER` / `SGLANG_MORI_NUM_WORKERS` / `SGLANG_MORI_TRANSFER_SHARDS` | `4` / `4` / `8` | 64K/128K 大 KV 或高并发下可做二次调优 |
| Aux 元数据走 RDMA | `SGLANG_MORI_SEND_AUX_RDMA=1` | `False` | 默认走 TCP，开启后测试小请求 TTFT 是否有收益 |
| 高并发反压 / QP 深度 | `MORI_IO_QP_MAX_SEND_WR=16384` `MORI_IO_QP_MAX_CQE=32768` | 驱动默认 | 高并发扫频出现超时或反压时参考调大 |
| 已知不兼容项 | `SGLANG_DISAGG_STAGING_BUFFER` | `False` | MoRI 后端不支持 Staging Buffer，脚本已自动 `unset` |
| 单机环回 `status=12` | `MORI_RDMA_DEVICES=bnxt_re0` | — | 多 Rail 拓扑各口分属不同 `/64` 子网，单机环回测试只能指定单张网卡 |
| 关于 `mori-cco` / VMM 问题 | — | — | PD 分离仅使用 `mori-io`（`BackendType.RDMA`），不涉及 `mori-cco`（EPv2）的 HIP VMM 路径 |
