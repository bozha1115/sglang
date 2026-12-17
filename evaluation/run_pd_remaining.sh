#!/usr/bin/env bash
# 无人值守跑完双机 1P1D (PORT=8000) 全部剩余压测：
#   1) 断点续跑 run_conc_sweep.sh (27 组高并发)
#   2) 方式 1 Scenario 2 & 3 (Prefill + 1P1D 端到端，含 SLO 汇总)
#   3) 方式 1 Scenario 1 (48 组 Prefill，含 SLO 汇总)
set -euo pipefail

EVAL_DIR="/root/workspace/sglang/evaluation"
PORT="${PORT:-8000}"
MODEL="${MODEL:-/models/DeepSeek-V4.1-Flash}"
BENCH_EXTRA="${BENCH_EXTRA:-}"
export PORT MODEL BENCH_EXTRA

cd "$EVAL_DIR"

echo "=== [$(date -Is)] Phase 1: Resume run_conc_sweep.sh ==="
MODEL_TITLE="DeepSeek-V4.1-Flash 1P1D (TP8+TP8)" \
  ./run_conc_sweep.sh results/pd_flash_conc_sweep.jsonl

echo "=== [$(date -Is)] Phase 2A: Scenario 2 & 3 Prefill (output=1) ==="
cd "$EVAL_DIR/pd_split"
SUFFIX=_pd ./run_scenarios.sh P

echo "=== [$(date -Is)] Phase 2B: Scenario 2 & 3 1P1D E2E (with real Decode) ==="
source ./common.sh

run_e2e_scen() {
  local isl=$1 cache=$2 osl=$3 res=$4 slo=$5
  local k name
  k=$(klabel "$isl")
  name=$(basename "${res%.jsonl}")
  mkdir -p results logs

  alive || { echo "!! server $URL not healthy, stop"; exit 1; }
  local w
  w=$(dataset "$isl" 0 16) || exit 1
  echo "== [$(date +%T)] E2E warmup ISL=$k"
  flush; bench "$w" 16 8 8 /dev/null > "logs/${name}_warmup_${k}.log" 2>&1

  for CONC in 4 8 16 32; do
    local n=$((CONC * 2)); [ $n -lt 16 ] && n=16
    local tag="mode=D;method=1p1d;isl=$isl;osl=$osl;cache=$cache;conc=$CONC"
    if done_tag "$res" "$tag"; then echo "-- skip $tag (done)"; continue; fi
    local d
    d=$(dataset "$isl" "$cache" "$n") || exit 1
    alive || { echo "!! server not healthy, stop at $tag"; exit 1; }
    echo "== [$(date +%T)] $tag n=$n"
    flush
    bench "${d%.jsonl}_warmup.jsonl" 8 1 1 /dev/null > /dev/null 2>&1
    local log="logs/${name}_${k}_c${cache}_out${osl}_conc${CONC}.log"
    bench "$d" "$osl" "$n" "$CONC" "$res" "$tag" > "$log" 2>&1
    line_summary "$log"
  done
  python3 summarize_pd.py "$res" --slo "$slo"
}

run_e2e_scen 65536 0.85 800 results/scen1_e2e_pd.jsonl \
  "ttft_mean=2000,ttft_p50=1500,ttft_p90=3500,ttft_p95=4000,ttft_p99=4500,tpot_mean=8.33"

run_e2e_scen 20480 0.9 350 results/scen2_e2e_pd.jsonl \
  "ttft_p95=7000,tpot_p95=30"

echo "=== [$(date -Is)] Phase 3: Scenario 1 Prefill (48 cases) ==="
./run_pure_prefill.sh results/pure_prefill_pd.jsonl

echo "=== [$(date -Is)] ALL 1P1D BENCHMARKS COMPLETED ==="
