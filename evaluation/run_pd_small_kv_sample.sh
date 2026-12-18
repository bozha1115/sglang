#!/usr/bin/env bash
# 高并发、高频离散小块 KV 传输抽样对比脚本（同时适用于 MoRI 与 Mooncake）
#
# 用途：补充原长上下文 Guide 未覆盖的高 QPS / 小增量 / 无 flush 碎片化 KV 场景，
#       在两端分别以相同命令执行即可得到同口径对比表（每端预计 10~15 分钟）。
#
# 抽样用例（共 8 组，适配 --max-running-requests 136）：
#   1) 短输入高并发 (Cache=0%，每次测前 flush_cache):
#        - ISL=2K, OSL=128, Conc=64 (n=256) / Conc=128 (n=512)
#        - ISL=4K, OSL=256, Conc=64 (n=256) / Conc=128 (n=512)
#   2) 高缓存小增量 (类 Scenario 3，ISL=20K, Cache=90% -> ~2K 新 token, OSL=350):
#        - Conc=32 (n=128) / Conc=64 (n=256)
#   3) 无 flush_cache 连续混跑碎片化测试 (ISL=4K, Cache=50%, OSL=128, Conc=128):
#        - seed=101 (n=256) 后紧接 seed=102 (n=256)，不清空缓存，制造 KV 页回收复用碎片
#
# 用法：
#   # MoRI 侧运行（默认 BACKEND_TAG=mori）：
#   PORT=8000 BACKEND_TAG=mori ./run_pd_small_kv_sample.sh
#   # Mooncake 侧运行（用于生成同口径基线）：
#   PORT=8000 BACKEND_TAG=mooncake ./run_pd_small_kv_sample.sh
#
# 可选覆盖：
#   PORT=8000                  Router 端口
#   MODEL=/models/DeepSeek-V4.1-Flash
#   BACKEND_TAG=mori           本次结果标签（输出 results/pd_${BACKEND_TAG}_small_kv_sample.jsonl）
#   BASE_TAG=mooncake          自动对比的基线标签（基线不存在时自动跳过并正常退出）
set -euo pipefail

EVAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$EVAL_DIR"

PORT="${PORT:-8000}"
MODEL="${MODEL:-/models/DeepSeek-V4.1-Flash}"
SERVED="${SERVED:-$MODEL}"
DATA="${DATA:-data}"
BACKEND_TAG="${BACKEND_TAG:-mori}"
BASE_TAG="${BASE_TAG:-mooncake}"

URL="http://127.0.0.1:${PORT}"
RES="results/pd_${BACKEND_TAG}_small_kv_sample.jsonl"
BASE_RES="results/pd_${BASE_TAG}_small_kv_sample.jsonl"

mkdir -p "$DATA" results logs

alive() { curl -sf -m 10 "${URL}/health" >/dev/null; }
flush() { curl -s -m 60 -X POST "${URL}/flush_cache" >/dev/null; sleep 2; }
done_tag() { [[ -f "$RES" ]] && grep -q "\"tag\": \"$1\"" "$RES"; }

ensure_dataset() { # $1=isl $2=cache $3=num_prompts $4=seed $5=out_path
  local isl=$1 cache=$2 n=$3 seed=$4 out=$5
  if [[ ! -f "$out" ]]; then
    HF_DATASETS_OFFLINE=1 python3 gen_dataset.py \
      --model "$MODEL" --input-len "$isl" --cache-ratio "$cache" \
      --num-prompts "$n" --seed "$seed" --out "$out"
  fi
}

bench() { # $1=dataset $2=osl $3=n $4=conc $5=out_file [$6=tag]
  python3 -m sglang.bench_serving --backend sglang --base-url "$URL" \
    --model "$MODEL" --served-model-name "$SERVED" \
    --dataset-name custom --dataset-path "$1" --sharegpt-output-len "$2" \
    --num-prompts "$3" --max-concurrency "$4" --request-rate inf \
    --warmup-requests 0 --cache-report --disable-tqdm \
    --output-file "$5" ${6:+--tag "$6"}
}

run_case() { # $1=isl $2=osl $3=cache $4=conc $5=n $6=seed $7=do_flush $8=note
  local isl=$1 osl=$2 cache=$3 conc=$4 n=$5 seed=$6 do_flush=$7 note=$8
  local k="$((isl / 1024))k"
  local ds="${DATA}/in${k}_c${cache}_n${n}_s${seed}.jsonl"
  local tag="isl=${isl};osl=${osl};cache=${cache};conc=${conc}"
  [[ -n "$note" ]] && tag="${tag};note=${note}"

  if done_tag "$tag"; then
    echo "-- skip ${tag} (done)"
    return 0
  fi

  ensure_dataset "$isl" "$cache" "$n" "$seed" "$ds"
  alive || { echo "!! server ${URL} not healthy at ${tag}"; exit 1; }
  echo "== [$(date +%T)] ${tag} n=${n} flush=${do_flush}"

  if [[ "$do_flush" == "1" ]]; then
    flush
  fi
  if [[ "$cache" != "0" ]]; then
    bench "${ds%.jsonl}_warmup.jsonl" 8 1 1 /dev/null >/dev/null 2>&1
  fi

  local safe_note="${note:-std}"
  local log="logs/pd_${BACKEND_TAG}_small_kv_${k}_out${osl}_c${cache}_conc${conc}_${safe_note}.log"
  bench "$ds" "$osl" "$n" "$conc" "$RES" "$tag" > "$log" 2>&1
  grep -E "Successful requests|Mean TTFT|P90 TTFT|P99 TTFT|Mean TPOT|Output token throughput|Request throughput" "$log" \
    | tr -s ' ' | paste -sd'|' -
}

alive || { echo "!! router/server ${URL} not healthy"; exit 1; }

echo "=== [$(date -Is)] Warmup (ISL=2K, n=16, Conc=16) ==="
ensure_dataset 2048 0 16 0 "${DATA}/in2k_c0_n16_s0.jsonl"
flush
bench "${DATA}/in2k_c0_n16_s0.jsonl" 16 16 16 /dev/null > "logs/pd_${BACKEND_TAG}_small_kv_warmup.log" 2>&1

echo "=== [$(date -Is)] Part 1: Short-input high-concurrency (Cache=0%) ==="
run_case 2048 128 0 64  256 0 1 ""
run_case 2048 128 0 128 512 0 1 ""
run_case 4096 256 0 64  256 0 1 ""
run_case 4096 256 0 128 512 0 1 ""

echo "=== [$(date -Is)] Part 2: High-cache small-delta (ISL=20K, Cache=90%, OSL=350) ==="
run_case 20480 350 0.9 32 128 0 1 ""
run_case 20480 350 0.9 64 256 0 1 ""

echo "=== [$(date -Is)] Part 3: No-flush fragmented KV stress (ISL=4K, Cache=50%, OSL=128, Conc=128) ==="
# 先清空一次，随后连续跑两组不同共享前缀且不 flush_cache，观察页碎片化后的尾延迟
flush
run_case 4096 128 0.5 128 256 101 0 "frag1"
run_case 4096 128 0.5 128 256 102 0 "frag2"

echo "=== [$(date -Is)] Part 4: Compare against baseline (${BASE_TAG}, optional) ==="
if [[ "$BACKEND_TAG" != "$BASE_TAG" && -f "$BASE_RES" && -f "$RES" ]]; then
  python3 compare_pd_backends.py \
    --base "$BASE_RES" --base-name "$BASE_TAG" \
    --cand "$RES" --cand-name "$BACKEND_TAG" \
    --out "results/compare_small_kv_${BASE_TAG}_vs_${BACKEND_TAG}"
else
  echo "-- skip comparison (baseline ${BASE_RES} not found or same tag)"
fi

echo "=== [$(date -Is)] SMALL-KV SAMPLE BENCHMARK COMPLETED (${RES}) ==="
