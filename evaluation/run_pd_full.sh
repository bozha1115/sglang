#!/usr/bin/env bash
# 无人值守跑完双机 1P1D (PORT=8000) 全量 127 组压测（支持断点续跑、支持 SUFFIX 独立落盘）：
#   Phase 0: Needle 精度冒烟 (9 cases, 32K/64K/128K)
#   Phase 1: Prefix-Cache 矩阵 (36 cases, N=64) -> results/pd_flash_matrix${SUFFIX}.jsonl
#   Phase 2: 高并发扫描 (27 cases, conc=16/32/64) -> results/pd_flash_conc_sweep${SUFFIX}.jsonl
#   Phase 3: Scenario 2 & 3 (Prefill 8 cases + 1P1D E2E 8 cases)
#   Phase 4: Scenario 1 Prefill (48 cases) -> pd_split/results/pure_prefill_pd${SUFFIX}.jsonl
# 用法示例：
#   SUFFIX=_8nic MODEL_TITLE="DeepSeek-V4.1-Flash 1P1D Mooncake 8-NIC (TP8+TP8)" ./run_pd_full.sh
set -euo pipefail

EVAL_DIR="/root/workspace/sglang/evaluation"
PORT="${PORT:-8000}"
PREFILL_URL="${PREFILL_URL:-http://gpu-1:30000}"
DECODE_URL="${DECODE_URL:-http://gpu-20:30000}"
EXPECT_TP="${EXPECT_TP:-8}"
EXPECT_BACKEND="${EXPECT_BACKEND:-mooncake}"
MIN_IB_NICS="${MIN_IB_NICS:-8}"
EXPECT_REPLAY="${EXPECT_REPLAY:-1}"
MODEL="${MODEL:-/models/DeepSeek-V4.1-Flash}"
SUFFIX="${SUFFIX:-}"
MODEL_TITLE="${MODEL_TITLE:-DeepSeek-V4.1-Flash 1P1D${SUFFIX} (TP8+TP8)}"
BENCH_EXTRA="${BENCH_EXTRA:-}"
export PORT MODEL BENCH_EXTRA

cd "$EVAL_DIR"
mkdir -p logs results pd_split/logs pd_split/results

curl -sf -m 10 "http://127.0.0.1:${PORT}/health" >/dev/null || {
  echo "!! Router http://127.0.0.1:${PORT} not healthy, start Prefill/Decode/Router first"
  exit 1
}

echo "=== [$(date -Is)] Pre-flight check: GPUs (TP), backend, RDMA NICs, SWA replay ==="
python3 - "$PREFILL_URL" "$DECODE_URL" "$EXPECT_TP" "$EXPECT_BACKEND" "$MIN_IB_NICS" "$EXPECT_REPLAY" <<'PY'
import json, sys, urllib.request

prefill_url, decode_url, exp_tp, exp_backend, min_nics, exp_replay = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
)
for role, url in [("prefill", prefill_url), ("decode", decode_url)]:
    with urllib.request.urlopen(f"{url}/server_info", timeout=10) as resp:
        info = json.loads(resp.read())
    tp = info.get("tp_size")
    mode = info.get("disaggregation_mode")
    backend = info.get("disaggregation_transfer_backend")
    replay = info.get("enable_decoder_swa_bounded_replay")
    ib_raw = info.get("disaggregation_ib_device") or ""
    nics = [x.strip() for x in str(ib_raw).split(",") if x.strip()]
    print(f"  [{role}] {url} | tp_size={tp} | mode={mode} | backend={backend} | replay={replay} | ib_nics({len(nics)})={ib_raw}")
    assert mode == role, f"{url}: expected disaggregation_mode={role}, got {mode}"
    assert tp == exp_tp, f"{url}: expected tp_size={exp_tp}, got {tp}"
    if exp_backend:
        assert backend == exp_backend, f"{url}: expected backend={exp_backend}, got {backend}"
    if min_nics > 0:
        assert len(nics) >= min_nics, f"{url}: expected >= {min_nics} RDMA NICs, got {len(nics)} ({ib_raw})"
    if exp_replay:
        assert replay is True, f"{url}: expected enable_decoder_swa_bounded_replay=True, got {replay}"
print("Pre-flight check PASSED.")
PY

echo "=== [$(date -Is)] Phase 0: Needle accuracy check (suffix=${SUFFIX:-none}) ==="
NEEDLE_TAG="pd_flash_needle${SUFFIX}"
if [ ! -f "results/needle_${NEEDLE_TAG}.json" ]; then
  URL="http://127.0.0.1:${PORT}" python3 -I needle_check.py "$NEEDLE_TAG" "$MODEL" .corpus_ids.json
else
  echo "-- skip needle_${NEEDLE_TAG} (done)"
fi

echo "=== [$(date -Is)] Phase 1: Prefix-Cache Matrix (36 cases) ==="
MODEL_TITLE="$MODEL_TITLE" \
  ./run_matrix.sh 64 "results/pd_flash_matrix${SUFFIX}.jsonl"

echo "=== [$(date -Is)] Phase 2: High-Concurrency Sweep (27 cases) ==="
MODEL_TITLE="$MODEL_TITLE" \
  ./run_conc_sweep.sh "results/pd_flash_conc_sweep${SUFFIX}.jsonl"

echo "=== [$(date -Is)] Phase 3A: Scenario 2 & 3 Prefill (output=1) ==="
cd "$EVAL_DIR/pd_split"
SUFFIX="_pd${SUFFIX}" ./run_scenarios.sh P

echo "=== [$(date -Is)] Phase 3B: Scenario 2 & 3 1P1D E2E (with real Decode) ==="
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
    local tag="mode=D;method=1p1d${SUFFIX};isl=$isl;osl=$osl;cache=$cache;conc=$CONC"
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

run_e2e_scen 65536 0.85 800 "results/scen1_e2e_pd${SUFFIX}.jsonl" \
  "ttft_mean=2000,ttft_p50=1500,ttft_p90=3500,ttft_p95=4000,ttft_p99=4500,tpot_mean=8.33"

run_e2e_scen 20480 0.9 350 "results/scen2_e2e_pd${SUFFIX}.jsonl" \
  "ttft_p95=7000,tpot_p95=30"

echo "=== [$(date -Is)] Phase 4: Scenario 1 Prefill (48 cases) ==="
./run_pure_prefill.sh "results/pure_prefill_pd${SUFFIX}.jsonl"

echo "=== [$(date -Is)] ALL 1P1D BENCHMARKS COMPLETED (suffix=${SUFFIX:-none}) ==="
