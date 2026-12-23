#!/usr/bin/env bash
# DeepSeek-V4-Pro-0813 on 8 GPUs with the MegaMoE TP kernels of the mega-tp AITER (MI325X, gfx942).
#
# TP8 / EP1. MoE = aiter MegaMoeTPGfx942 "DeepSeek-V4-Pro TP8" (--moe-a2a-backend megamoe): every GPU holds all 384
# routed experts at I/8 (MXFP4 weights, FP8 activations) and 1/8 of the shared expert; "ar" for decode, "ag_rs" for
# larger batches. The A16WMIX MoE of evaluation/launch_server_pro.sh is not used. Dense 128x128 block-FP8 GEMMs on
# CK, attention / indexer as evaluation/launch_server_pro.sh. DSpark speculative decoding on (draft MoE on Triton).
# Validation: megamoe-pro-1223.md.
#
# Needs: setup_aiter_megatp.sh (/opt/aiter-megatp, /opt/venv-megatp with FlyDSL 0.5.3) and SGLang from this checkout
# with the Pro MegaMoE support (dsv41-flash-gfx942: 128x128 shared-expert scales, hash-routed layers); /opt/sglang
# does not have it.
#
# Usage: [VAR=value ...] bash evaluation-megatp/launch_pro_megamoe.sh [extra sglang args]
#   MODEL (/models/DeepSeek-V4-Pro-0813)   HOST (127.0.0.1)   PORT (30000)   MEM_FRAC (0.90)
#   DSPARK (1) | 0   DSPARK_GAMMA (empty = the checkpoint's dspark_block_size, 5)
#   AITER_MEGATP_ROOT (/opt/aiter-megatp)   PYTHON_BIN (/opt/venv-megatp/bin/python)   SGLANG_ROOT (this checkout)
#   MEGA_LOCAL_TOKENS (8192)
#   SGLANG_LAUNCHER_DRY_RUN=1  print the command and environment, start nothing
_USER_JIT_DIR="${AITER_JIT_DIR:-}"
set -euo pipefail
die() { printf 'FATAL: %s\n' "$*" >&2; exit 2; }
HERE="$(cd "$(dirname "$0")" && pwd)"

# Drop aiter configuration inherited from other launchers; an AITER_JIT_DIR given by the caller is kept.
for name in ${!AITER_CONFIG_@}; do unset "$name"; done
unset SGLANG_SRC AITER_SRC AITER_COMPAT_OVERLAY BEST_CONFIG LOAD_BEST_CONFIG
unset AITER_JIT_DIR AITER_META_DIR AITER_ASM_DIR AITER_TUNED_CONFIGS_JSON
[[ -z "$_USER_JIT_DIR" ]] || export AITER_JIT_DIR="$_USER_JIT_DIR"
unset HIPBLASLT_TUNING_OVERRIDE_FILE CK_DIR HIP_KITTENS_DIR SGLANG_MEGA_EP_AITER_SRC
# A16WMIX switches of evaluation/launch_server_pro.sh: not wanted here.
unset AITER_GFX942_DSV41_EXACT_MXFP4_A16W4_EP1 AITER_GFX942_DSV4_PRO_A16WMIX AITER_A16WMIX_FP8 AITER_A16WMIX_FP8_S2

MODEL="${MODEL:-/models/DeepSeek-V4-Pro-0813}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
MEM_FRAC="${MEM_FRAC:-0.90}"
DSPARK="${DSPARK:-1}"
DSPARK_GAMMA="${DSPARK_GAMMA:-}"
MEGA_LOCAL_TOKENS="${MEGA_LOCAL_TOKENS:-8192}"
AITER_MEGATP_ROOT="${AITER_MEGATP_ROOT:-/opt/aiter-megatp}"
PYTHON_BIN="${PYTHON_BIN:-/opt/venv-megatp/bin/python}"
SGLANG_ROOT="${SGLANG_ROOT:-$(cd "$HERE/.." && pwd)}"
[[ "$DSPARK" == 0 || "$DSPARK" == 1 ]] || die "DSPARK must be 0 or 1 (got $DSPARK)"
[[ -x "$PYTHON_BIN" ]] || die "missing $PYTHON_BIN (run setup_aiter_megatp.sh)"
[[ -d "$AITER_MEGATP_ROOT/aiter/ops/flydsl/kernels/mega_moe_tp_gfx942" ]] \
  || die "$AITER_MEGATP_ROOT has no MegaMoE TP kernels (run setup_aiter_megatp.sh)"
grep -q 'is_hash' "$SGLANG_ROOT/python/sglang/srt/layers/moe/mega_moe_gfx942.py" 2>/dev/null \
  || die "$SGLANG_ROOT has no Pro MegaMoE support (needs dsv41-flash-gfx942 with hash-layer routing in mega_moe_gfx942.py)"
if [[ "${SGLANG_LAUNCHER_DRY_RUN:-0}" == 0 ]]; then
  [[ -f "$MODEL/config.json" ]] || die "missing config.json in model directory: $MODEL"
fi

export PYTHONPATH="$AITER_MEGATP_ROOT:$SGLANG_ROOT/python"
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export SGLANG_USE_AITER=1

# ---- MoE: MXFP4 experts stay packed FP4 for MegaMoE (no FP8 dequant, no int4) ---------------------------------------
export SGLANG_DSV4_FP4_DEQUANT=0 SGLANG_GFX942_MXFP4_INT4=false
export SGLANG_USE_AITER_MOE_GU_ITLV=0
export SGLANG_AMD_USE_FLYDSL_MEGA_MOE=1 SGLANG_GFX942_MEGA_MOE=tp
export SGLANG_MEGA_TP_AITER_SRC="$AITER_MEGATP_ROOT"
export SGLANG_GFX942_MEGA_TP_DECODE_AR=1 SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT=1 SGLANG_GFX942_MEGA_TP_W2H_ONLY=1
export SGLANG_GFX942_MEGA_MOE_MAX_LOCAL_TOKENS="$MEGA_LOCAL_TOKENS"
export MORI_SHMEM_HEAP_SIZE="${MORI_SHMEM_HEAP_SIZE:-16G}"

# ---- dense 128x128 block-FP8 GEMM on CK (aiter Triton has no tuned configs for Pro's decode shapes) ------------------
export SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK="${SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK:-1}"

# ---- attention / indexer (as evaluation/launch_server_pro.sh) -------------------------------------------------------
export SGLANG_OPT_USE_FUSED_QK_NORM_ROPE=0
export SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE=1
export SGLANG_HACK_FLASHMLA_BACKEND=triton
# The FlyDSL FP4 indexer needs gfx950 instructions; gfx942 takes Triton.
export SGLANG_DSV41_TRITON_FP4_INDEXER=1 SGLANG_HIP_FP4_INDEXER_ROWGROUP=0

SPEC_ARGS=()
if [[ "$DSPARK" == 1 ]]; then
  # Draft MoE on Triton; SGLANG_DSV41_DSPARK_DRAFT_INT4 computes wrong on Pro, leave it off.
  SPEC_ARGS=(--speculative-algorithm DSPARK --speculative-moe-runner-backend triton)
  [[ -z "$DSPARK_GAMMA" ]] || SPEC_ARGS+=(--speculative-dspark-block-size "$DSPARK_GAMMA")
fi

# context 135168 = 128K input + 2K output + margin. The shared expert runs inside MegaMoE (no shared-experts fusion).
CMD=("$PYTHON_BIN" -m sglang.launch_server
  --model-path "$MODEL" --served-model-name deepseek-v4-pro
  --host "$HOST" --port "$PORT"
  --tp 8 --context-length 135168
  --chunked-prefill-size 8192 --enable-mixed-chunk
  --max-running-requests 32 --mem-fraction-static "$MEM_FRAC"
  --kv-cache-dtype fp8_e4m3
  --cuda-graph-max-bs-decode 32 --cuda-graph-backend-prefill disabled
  --enable-cache-report --watchdog-timeout 3600
  --moe-a2a-backend megamoe --moe-runner-backend auto --disable-shared-experts-fusion
  "${SPEC_ARGS[@]}" "$@")

if [[ "${SGLANG_LAUNCHER_DRY_RUN:-0}" == 1 ]]; then
  env | grep -E '^(SGLANG_|AITER_|MORI_|PYTHONPATH=)' | sort
  printf '%q ' "${CMD[@]}"; echo
  exit 0
fi
printf '[dsv4-pro-megamoe] model=%s port=%s dspark=%s mem_frac=%s aiter=%s sglang=%s\n' \
  "$MODEL" "$PORT" "$DSPARK" "$MEM_FRAC" "$AITER_MEGATP_ROOT" "$SGLANG_ROOT" >&2
exec "${CMD[@]}"
