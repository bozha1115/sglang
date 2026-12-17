#!/usr/bin/env bash
# MoRI 1P1D 代表性抽样性能测试脚本（复用现有数据集与压测脚本，与 Mooncake 同口径对比）
#
# 抽样内容（默认共 9 组，覆盖长上下文 KV 传输、前缀缓存、高并发与业务 SLO）：
#   1) Matrix 抽样 (Conc=8):
#        - ISL 32K/64K/128K x OSL 1024 x Cache 0% (3 组)
#        - ISL 64K x OSL 1024 x Cache 60%         (1 组)
#   2) 高并发抽样 (Cache=0%):
#        - ISL 64K  x OSL 2048 x Conc 16, 64      (2 组)
#        - ISL 128K x OSL 1024 x Conc 16          (1 组)
#   3) Scenario 2 E2E 抽样 (RUN_SCEN2=1 时执行):
#        - ISL 65536, Cache 85%, OSL 800, Conc 8, 32 (2 组)
#
# 用法：
#   PORT=8000 ./run_pd_mori_sample.sh
#   # 可选覆盖：
#   #   MATRIX_N=64        Matrix 每组请求数（默认 64，与 Mooncake 基线一致）
#   #   RUN_SCEN2=0        跳过 Scenario 2 E2E 抽样
#   #   TAG_SUFFIX=mori_2nic 结果文件后缀（默认 mori）
set -euo pipefail

EVAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$EVAL_DIR"

export PORT="${PORT:-8000}"
export MODEL="${MODEL:-/models/DeepSeek-V4.1-Flash}"
MATRIX_N="${MATRIX_N:-64}"
RUN_SCEN2="${RUN_SCEN2:-1}"
TAG_SUFFIX="${TAG_SUFFIX:-mori}"

MATRIX_RES="results/pd_${TAG_SUFFIX}_matrix_sample.jsonl"
CONC_RES="results/pd_${TAG_SUFFIX}_conc_sample.jsonl"
SCEN2_RES="pd_split/results/scen1_e2e_pd_${TAG_SUFFIX}_sample.jsonl"

URL="http://127.0.0.1:${PORT}"
curl -sf -m 10 "${URL}/health" >/dev/null || { echo "!! router/server ${URL} not healthy"; exit 1; }

echo "=== [$(date -Is)] Phase 1A: Matrix sample (ISL 32K/64K/128K, OSL 1024, Cache 0) ==="
MODEL_TITLE="DeepSeek-V4.1-Flash 1P1D MoRI (${TAG_SUFFIX})" \
  ISLS="32768 65536 131072" OSLS="1024" CACHES="0" \
  ./run_matrix.sh "$MATRIX_N" "$MATRIX_RES"

echo "=== [$(date -Is)] Phase 1B: Matrix sample (ISL 64K, OSL 1024, Cache 0.6) ==="
MODEL_TITLE="DeepSeek-V4.1-Flash 1P1D MoRI (${TAG_SUFFIX})" \
  ISLS="65536" OSLS="1024" CACHES="0.6" \
  ./run_matrix.sh "$MATRIX_N" "$MATRIX_RES"

echo "=== [$(date -Is)] Phase 2A: High-concurrency sample (ISL 64K, OSL 2048, Conc 16/64) ==="
MODEL_TITLE="DeepSeek-V4.1-Flash 1P1D MoRI (${TAG_SUFFIX})" \
  ISLS="65536" OSLS="2048" CONCS="16 64" \
  ./run_conc_sweep.sh "$CONC_RES"

echo "=== [$(date -Is)] Phase 2B: High-concurrency sample (ISL 128K, OSL 1024, Conc 16) ==="
MODEL_TITLE="DeepSeek-V4.1-Flash 1P1D MoRI (${TAG_SUFFIX})" \
  ISLS="131072" OSLS="1024" CONCS="16" \
  ./run_conc_sweep.sh "$CONC_RES"

if [[ "$RUN_SCEN2" == "1" ]]; then
  echo "=== [$(date -Is)] Phase 3: Scenario 2 E2E sample (ISL 64K, Cache 85%, OSL 800, Conc 8/32) ==="
  (
    set +u
    BENCH_EXTRA="${BENCH_EXTRA:-}"
    cd "$EVAL_DIR/pd_split"
    source ./common.sh
    res="results/scen1_e2e_pd_${TAG_SUFFIX}_sample.jsonl"
    name="$(basename "${res%.jsonl}")"
    mkdir -p results logs

    w="$(dataset 65536 0 16)"
    flush; bench "$w" 16 8 8 /dev/null > "logs/${name}_warmup_64k.log" 2>&1

    for CONC in 8 32; do
      n=$((CONC * 2)); [[ $n -lt 16 ]] && n=16
      tag="mode=D;method=1p1d;isl=65536;osl=800;cache=0.85;conc=${CONC}"
      if done_tag "$res" "$tag"; then echo "-- skip $tag (done)"; continue; fi
      d="$(dataset 65536 0.85 "$n")"
      alive || { echo "!! server not healthy at $tag"; exit 1; }
      echo "== [$(date +%T)] $tag n=$n"
      flush
      bench "${d%.jsonl}_warmup.jsonl" 8 1 1 /dev/null >/dev/null 2>&1
      log="logs/${name}_64k_c0.85_out800_conc${CONC}.log"
      bench "$d" 800 "$n" "$CONC" "$res" "$tag" > "$log" 2>&1
      line_summary "$log"
    done
    python3 summarize_pd.py "$res" --slo "ttft_mean=2000,ttft_p50=1500,ttft_p90=3500,ttft_p95=4000,ttft_p99=4500,tpot_mean=8.33"
  )
fi

echo "=== [$(date -Is)] Phase 4: Compare against Mooncake baseline (optional) ==="
if [[ -f results/pd_flash_matrix.jsonl && -f "$MATRIX_RES" ]]; then
  python3 compare_pd_backends.py \
    --base results/pd_flash_matrix.jsonl --base-name Mooncake \
    --cand "$MATRIX_RES" --cand-name "MoRI(${TAG_SUFFIX})" \
    --out "results/compare_matrix_mooncake_vs_${TAG_SUFFIX}"
else
  echo "-- skip matrix comparison (Mooncake baseline results/pd_flash_matrix.jsonl not found)"
fi
if [[ -f results/pd_flash_conc_sweep.jsonl && -f "$CONC_RES" ]]; then
  python3 compare_pd_backends.py \
    --base results/pd_flash_conc_sweep.jsonl --base-name Mooncake \
    --cand "$CONC_RES" --cand-name "MoRI(${TAG_SUFFIX})" \
    --out "results/compare_conc_mooncake_vs_${TAG_SUFFIX}"
else
  echo "-- skip conc comparison (Mooncake baseline results/pd_flash_conc_sweep.jsonl not found)"
fi
if [[ "$RUN_SCEN2" == "1" ]]; then
  if [[ -f pd_split/results/scen1_e2e_pd.jsonl && -f "$SCEN2_RES" ]]; then
    python3 compare_pd_backends.py \
      --base pd_split/results/scen1_e2e_pd.jsonl --base-name Mooncake \
      --cand "$SCEN2_RES" --cand-name "MoRI(${TAG_SUFFIX})" \
      --out "results/compare_scen2_mooncake_vs_${TAG_SUFFIX}"
  else
    echo "-- skip scen2 comparison (Mooncake baseline pd_split/results/scen1_e2e_pd.jsonl not found)"
  fi
fi

echo "=== [$(date -Is)] MoRI SAMPLE BENCHMARK COMPLETED ==="
