#!/bin/bash
# Requires eight idle GPUs; see README.md for shapes and timing limitations.
set -e
D=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$D/results_tp4}
LOGS=${LOGS:-$D/logs_tp4}
DECODE_MS=${DECODE_MS:-1,2,4,8,16,24,32,48,64,96,128,192,256}
SHAPES=("32768 1280" "5120 8192" "1152 5120" "5120 576" "8192 1280" "5120 2048")
mkdir -p "$OUT" "$LOGS"
OUT=$(cd "$OUT" && pwd)
LOGS=$(cd "$LOGS" && pwd)

# Tuning and serving must not share GPUs.
busy=$(rocm-smi --showpids 2>/dev/null | grep -cE '^[0-9]+ ' || true)
if [ "$busy" != "0" ] && [ -z "$FORCE" ]; then
  echo "GPUs have $busy active processes; refusing to tune (FORCE=1 overrides)." >&2
  rocm-smi --showpids
  exit 1
fi

cd /tmp
pids=()
labels=()
i=0
for s in "${SHAPES[@]}"; do
  read -r n k <<< "$s"
  HIP_VISIBLE_DEVICES=$i python3 -I "$D/tune_fp8_gemm.py" --n "$n" --k "$k" --mode decode --ms "$DECODE_MS" \
    --out "$OUT" > "$LOGS/decode_${n}_${k}.log" 2>&1 &
  pids+=("$!")
  labels+=("decode N=$n K=$k on GPU $i")
  i=$((i+1))
done
for group in 0 1; do
  gpu=$((6+group))
  (
    for s in "${SHAPES[@]:group*3:3}"; do
      read -r n k <<< "$s"
      HIP_VISIBLE_DEVICES=$gpu python3 -I "$D/tune_fp8_gemm.py" --n "$n" --k "$k" --mode prefill \
        --out "$OUT" > "$LOGS/prefill_${n}_${k}.log" 2>&1
    done
  ) &
  pids+=("$!")
  labels+=("prefill group $group on GPU $gpu")
done

failed=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    continue
  else
    status=$?
    printf 'FAILED: %s (exit %s); see %s\n' "${labels[$i]}" "$status" "$LOGS" >&2
    failed=1
  fi
done
if [ "$failed" -ne 0 ]; then
  exit 1
fi
python3 -I "$D/gen_configs.py" "$OUT" "$D/configs_tp4"
echo ALL_DONE
