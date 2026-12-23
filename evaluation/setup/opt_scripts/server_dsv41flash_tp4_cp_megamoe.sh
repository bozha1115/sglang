#!/usr/bin/env bash
# DeepSeek-V4.1-Flash on gfx942, prefill validation: one TP4 instance (4 GPUs) with prefill context
# parallelism, decode attention TP and MegaMoE TP. Two instances (GPU 0-3 / 4-7) behind a router make the
# 8-GPU deployment. Defaults are the configuration validated on this branch; every setting is an
# overridable environment variable. See --help.
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
  cat <<'HELP'
Usage: [VAR=value ...] bash /opt/scripts/server_dsv41flash_tp4_cp_megamoe.sh [extra sglang args]

Defaults: PORT=30001 DEVS=0,1,2,3 NUMA=0 MEMFRAC=0.89 MAXRUN=136
  CHUNKED_PREFILL_SIZE=16384 MAX_PREFILL_TOKENS=16384 RADIX=on GRAPH=decode_only
  MODEL=/models/DeepSeek-V4.1-Flash OPT=1 BOUNDED_REPLAY=1
  MEGATP_AITER_SRC=/opt/aiter-megatp-m25 FLYDSL053=/opt/flydsl053   (installed by setup_env.sh)

Deployment:
  prefill  --enable-prefill-cp --attn-cp-size 4 --cp-strategy interleave: every rank prefills 1/4 of the
           new tokens with all 64 heads; KV is all-gathered, every rank keeps the whole KV.
  decode   --enable-cp-decode-attn-tp: every rank holds the whole batch and computes 16 heads.
  MoE      --moe-a2a-backend megamoe + SGLANG_GFX942_MEGA_MOE=tp: aiter MegaMoeTPGfx942 imported from
           MEGATP_AITER_SRC (luocheng25/aiter M25); ag_rs mode for prefill, ar mode for decode.
           Needs FlyDSL 0.5.3, put first on PYTHONPATH from FLYDSL053 (the default environment keeps 0.4.0).
  OPT=1    this branch's gfx942 switches: block-32 FP8 GEMM configs, BF16 weight cache, wo_a W8A16,
           sparse-attention head groups (OPT=0 leaves them at their defaults).
  BOUNDED_REPLAY=1  --enable-decoder-swa-bounded-replay. SGLang turns decoder SWA bounded replay on by
           default only without prefill CP; with CP it must be passed explicitly. It prefills only the rows the
           later layers need (prompt-logprob requests still compute every row), so it is not numerically
           equivalent to full prefill. 32K prefill throughput per instance: 74K tok/s with it, 48K without.
  A second instance: DEVS=4,5,6,7 NUMA=1 PORT=30002 (DIST_PORT defaults to PORT + 1233).

GRAPH: decode_only (validated) | off.   RADIX: on | off.
EXTRA_ARGS: extra sglang arguments, appended verbatim.

SGLANG_LAUNCHER_DRY_RUN=1 prints the resolved command and environment without touching a GPU.
HELP
  exit 0
fi

die() { printf 'FATAL: %s\n' "$*" >&2; exit 2; }

MODEL="${MODEL:-/models/DeepSeek-V4.1-Flash}"
PORT="${PORT:-30001}"
DEVS="${DEVS:-0,1,2,3}"
NUMA="${NUMA:-0}"
DIST_PORT="${DIST_PORT:-$((PORT + 1233))}"
HOST="${HOST:-127.0.0.1}"
MEMFRAC="${MEMFRAC:-0.89}"
MAXRUN="${MAXRUN:-136}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-16384}"
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-16384}"
RADIX="${RADIX:-on}"
GRAPH="${GRAPH:-decode_only}"
OPT="${OPT:-1}"
BOUNDED_REPLAY="${BOUNDED_REPLAY:-1}"
MEGATP_AITER_SRC="${MEGATP_AITER_SRC:-/opt/aiter-megatp-m25}"
FLYDSL053="${FLYDSL053:-/opt/flydsl053}"
SGLANG_ROOT="${SGLANG_ROOT:-/opt/sglang}"
AITER_ROOT="${AITER_ROOT:-/opt/aiter}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
SGLANG_LAUNCHER_DRY_RUN="${SGLANG_LAUNCHER_DRY_RUN:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
[[ "$OPT" == 0 || "$OPT" == 1 ]] || die "OPT must be 0 or 1"
[[ "$BOUNDED_REPLAY" == 0 || "$BOUNDED_REPLAY" == 1 ]] || die "BOUNDED_REPLAY must be 0 or 1"

if [[ "$SGLANG_LAUNCHER_DRY_RUN" != 1 ]]; then
  [[ -f "$MODEL/config.json" ]] || die "missing model: $MODEL"
  [[ -d "$MEGATP_AITER_SRC/aiter/ops/flydsl" ]] || die "missing MegaMoE TP tree: $MEGATP_AITER_SRC (see setup_env.sh)"
  [[ -d "$FLYDSL053/flydsl" ]] || die "missing FlyDSL 0.5.3 in $FLYDSL053 (see setup_env.sh)"
fi

[[ -f /opt/dsv4/env.sh ]] && . /opt/dsv4/env.sh
export PYTHONPATH="$FLYDSL053:$AITER_ROOT:$SGLANG_ROOT/python"
export FLYDSL_RUNTIME_CACHE_DIR="${FLYDSL_RUNTIME_CACHE_DIR:-$HOME/.cache/flydsl053}"
export TRITON_CACHE_AUTOTUNING="${TRITON_CACHE_AUTOTUNING:-1}"
export HIP_VISIBLE_DEVICES="$DEVS" CUDA_VISIBLE_DEVICES="$DEVS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False PYTORCH_ALLOC_CONF=expandable_segments:False
export PYTHONDONTWRITEBYTECODE=1 AITER_CONFIG_STAMP=2 AITER_REBUILD=0

# ---- gfx942 kernel switches of the evaluation launcher (../../launch_server_flash.sh) -------------------------------
export SGLANG_USE_AITER=1 SGLANG_USE_ROCM700A=1 SGLANG_MOE_PADDING=1
export AITER_FLYDSL_FORCE_REDUCE=1 AITER_FORCE_A8W4=0 AITER_GFX942_FP4_LUT_DEQUANT=1
export SGLANG_GFX942_FUSED_DSV41=1
export SGLANG_GFX942_LOWRATIO_INDEX_CACHE=1 SGLANG_GFX942_WOB_STRIDED_QUANT=1
export SGLANG_GFX942_SHARED_ACT_QUANT=1 SGLANG_GFX942_RMSNORM_ROW_STRIDED=1 SGLANG_GFX942_RMSNORM_PTQ=1
export GPTOSS_SWIGLU_MXFP4_BF16_BOUND=0 AITER_FLYDSL_FORCE=1 AITER_KSPLIT=0
export AITER_GFX942_DSV41_DIRECT_MXFP4_REPACK=1 AITER_GFX942_DSV41_EXACT_MXFP4_A16W4=1
export AITER_GFX942_DSV41_EXACT_MXFP4_A16W4_EP1=0 AITER_GFX942_DSV41_EP1_LARGEM_SPLITK_BF16=1
export AITER_GFX942_DSV41_EP1_TUNED_FLYDSL=1 AITER_GEMM2_CTA_PER_CU="${AITER_GEMM2_CTA_PER_CU:-32}"
export SGLANG_USE_AITER_MOE_GU_ITLV=0 AITER_GFX942_REUSE_MOE_TMP=1 AITER_GFX942_MOE_TMP_TOKENS=512
export SGLANG_DSV41_HIP_TORCH_HC_COMBINE=0 SGLANG_DSV41_HIP_TORCH_MHC="${SGLANG_DSV41_HIP_TORCH_MHC:-0}"
export SGLANG_GFX942_ROUTED_SHARED_ADD=1 SGLANG_DSV41_DISABLE_FUSED_AR_MHC=1
export SGLANG_GFX942_TRITON_BF16_TO_FP32=1 SGLANG_GFX942_TRITON_MHC_POST=0
export SGLANG_GFX942_FUSED_MHC_STATS=1 SGLANG_GFX942_WORKSPACE_TOKENS=512
export SGLANG_GFX942_ENGRAM_GATHER=1 SGLANG_GFX942_ENGRAM_KERNELS=1
export SGLANG_DSV41_TEXT_ONLY=1 SGLANG_GFX942_CPU_ATTN_SINK=1
export SGLANG_GFX942_TRITON_CONTIGUOUS=1 SGLANG_GFX942_TRITON_FLAT_COPY=1
export ROCM_QUICK_REDUCE_QUANTIZATION=NONE SGLANG_GFX942_MXFP4_INT4=false
export SGLANG_OPT_SWIGLU_CLAMP_FUSION=false SGLANG_HACK_FLASHMLA_BACKEND=triton
export SGLANG_DSV41_TORCH_DECODE_INDEXER=0 SGLANG_DSV41_TORCH_PREFILL_INDEXER=0
export SGLANG_DSV41_TRITON_FP4_INDEXER=1 HSA_NO_SCRATCH_RECLAIM=1
export SGLANG_GFX942_HC_MIX_STATS="${SGLANG_GFX942_HC_MIX_STATS:-full}"
export NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0 NCCL_DMABUF_ENABLE=0
export SGLANG_DISABLE_SYMMETRIC_ALLOCATIONS=1 SGLANG_DSV41_AITER_PREFILL_SCHEDULE_COMPAT=1
export SGLANG_DSV41_DSPARK_SPEC_MOE_CONTEXT=0 SGLANG_DSV41_DSPARK_DRAFT_INT4=0 SGLANG_DSV41_DSPARK_TRITON_BF16_MOE=0

# ---- prefill CP + MegaMoE TP -----------------------------------------------------------------------------------------
export SGLANG_DSV41_HIP_PREFILL_CP=1
export SGLANG_AMD_USE_FLYDSL_MEGA_MOE=1 SGLANG_GFX942_MEGA_MOE=tp
export SGLANG_MEGA_TP_AITER_SRC="$MEGATP_AITER_SRC"
export SGLANG_GFX942_MEGA_TP_DECODE_AR="${SGLANG_GFX942_MEGA_TP_DECODE_AR:-1}"
export SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT="${SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT:-1}"
export SGLANG_GFX942_MEGA_TP_W2H_ONLY="${SGLANG_GFX942_MEGA_TP_W2H_ONLY:-1}"
export SGLANG_GFX942_MEGA_MOE_MAX_LOCAL_TOKENS="${SGLANG_GFX942_MEGA_MOE_MAX_LOCAL_TOKENS:-8192}"

# ---- this branch's gfx942 switches (OPT=1) ----------------------------------------------------------------------------
if [[ "$OPT" == 1 ]]; then
  export SGLANG_OPT_HIP_BLOCK32_FP8_GEMM="${SGLANG_OPT_HIP_BLOCK32_FP8_GEMM:-1}"
  export SGLANG_OPT_HIP_BLOCK_FP8_BF16="${SGLANG_OPT_HIP_BLOCK_FP8_BF16:-1}"
  export SGLANG_OPT_HIP_WO_A_W8A16="${SGLANG_OPT_HIP_WO_A_W8A16:-1}"
  export SGLANG_GFX942_HIP_SPARSE_PREFILL_HEAD_GROUPS="${SGLANG_GFX942_HIP_SPARSE_PREFILL_HEAD_GROUPS:-1}"
  export SGLANG_GFX942_HIP_SPARSE_SPLITK_HEAD_GROUPS="${SGLANG_GFX942_HIP_SPARSE_SPLITK_HEAD_GROUPS:-1}"
  export SGLANG_GFX942_HIP_SPARSE_HG_ONE_LAUNCH="${SGLANG_GFX942_HIP_SPARSE_HG_ONE_LAUNCH:-1}"
fi

GRAPH_ARGS=()
case "$GRAPH" in
  decode_only) GRAPH_ARGS=(--cuda-graph-backend-decode full --cuda-graph-backend-prefill disabled) ;;
  off) GRAPH_ARGS=(--disable-cuda-graph) ;;
  *) die "GRAPH must be decode_only or off" ;;
esac
RADIX_ARGS=()
case "$RADIX" in off) RADIX_ARGS=(--disable-radix-cache) ;; on) ;; *) die "RADIX must be on or off" ;; esac
read -r -a EXTRA_ARGV <<< "$EXTRA_ARGS"
REPLAY_ARGS=()
[[ "$BOUNDED_REPLAY" == 1 ]] && REPLAY_ARGS=(--enable-decoder-swa-bounded-replay)

CMD=("$PYTHON_BIN" -m sglang.launch_server
  --model-path "$MODEL" --trust-remote-code --tp 4 --ep-size 1
  "${GRAPH_ARGS[@]}" "${RADIX_ARGS[@]}"
  --enable-prefill-cp --attn-cp-size 4 --cp-strategy interleave --enable-cp-decode-attn-tp "${REPLAY_ARGS[@]}"
  --moe-a2a-backend megamoe
  --json-model-override-args '{"language_model_only": true}'
  --max-running-requests "$MAXRUN" --chunked-prefill-size "$CHUNKED_PREFILL_SIZE" --max-prefill-tokens "$MAX_PREFILL_TOKENS"
  --mem-fraction-static "$MEMFRAC" --disable-shared-experts-fusion
  --moe-runner-backend auto --reasoning-parser auto --tool-call-parser auto
  --host "$HOST" --port "$PORT" --numa-node "$NUMA" "$NUMA" "$NUMA" "$NUMA"
  --dist-init-addr "127.0.0.1:$DIST_PORT" "${EXTRA_ARGV[@]}" "$@")

if [[ "$SGLANG_LAUNCHER_DRY_RUN" == 1 ]]; then
  printf '%q ' "${CMD[@]}"; echo
  env | grep -E '^(SGLANG_|AITER_|HIP_VISIBLE|PYTHONPATH|FLYDSL_)' | sort
  exit 0
fi
printf '[dsv41-tp4-cp-megamoe] model=%s devices=%s port=%s memfrac=%s opt=%s bounded_replay=%s megatp=%s\n' \
  "$MODEL" "$DEVS" "$PORT" "$MEMFRAC" "$OPT" "$BOUNDED_REPLAY" "$MEGATP_AITER_SRC"
exec "${CMD[@]}"
