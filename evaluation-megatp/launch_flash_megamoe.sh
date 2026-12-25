#!/usr/bin/env bash
# DeepSeek-V4.1-Flash on 4 GPUs with the MegaMoE TP kernels of the mega-tp AITER (MI325X, gfx942).
#
#   ROLE=prefill (default)  prefill split by token over the 4 GPUs (prefill CP4, interleave), decode attention split
#                           by head over the same 4 GPUs (--enable-cp-decode-attn-tp); MegaMoE "ag_rs" for prefill,
#                           "ar" for decode. Serves prefill and decode; MEMFRAC 0.89.
#   ROLE=decode             plain TP4 attention (no CP); the MoE row transport hands each GPU 1/4 of the rows and
#                           MegaMoE runs "ag_rs". Meant for a decode-only service; MEMFRAC 0.80 (0.89 runs out of
#                           memory on 32K prompts: attention takes the whole 16K chunk on every GPU).
# Both: MoE = aiter MegaMoeTPGfx942 (--moe-a2a-backend megamoe, every GPU all 384 experts at I/4, shared expert inside),
# decoder SWA bounded replay on, block-32 FP8 GEMM + BF16 cache + head groups + wo_a W8A16 (this branch's switches),
# and the prefill-CP switches of 0ab48b765a (fused combine, MLA share, early embed, ... see below).
# Validation: megamoe-flash-1221.md. Not validated yet: PD disaggregation between a ROLE=prefill and a ROLE=decode
# service (extra sglang args such as --disaggregation-mode pass through), DSpark, Pro.
#
# Needs: setup_aiter_megatp.sh (/opt/aiter-megatp with the MegaMoE kernels, /opt/venv-megatp with FlyDSL 0.5.3) and
# SGLang from this checkout (dsv41-flash-gfx942 with the MegaMoE integration; /opt/sglang does not have it).
#
# Usage: [VAR=value ...] bash evaluation-megatp/launch_flash_megamoe.sh [extra sglang args]
#   ROLE (prefill) | decode    DEVS (0,1,2,3)   NUMA (0)   PORT (30001)   HOST (127.0.0.1)   MEMFRAC (per ROLE)
#   MODEL (/models/DeepSeek-V4.1-Flash)   MAXRUN (136)
#   CHUNKED_PREFILL_SIZE (49152 for ROLE=prefill with --disaggregation-mode prefill, else 16384)
#   MAX_PREFILL_TOKENS (= CHUNKED_PREFILL_SIZE)   MEGA_LOCAL_TOKENS (16384 with the 49152 chunk, else 8192)
#   AITER_MEGATP_ROOT (/opt/aiter-megatp)   PYTHON_BIN (/opt/venv-megatp/bin/python)   SGLANG_ROOT (this checkout)
#   GRAPH (decode_only) | off   RADIX (on) | off
#   SGLANG_LAUNCHER_DRY_RUN=1  print the command and environment, start nothing
_USER_JIT_DIR="${AITER_JIT_DIR:-}"
set -euo pipefail
die() { printf 'FATAL: %s\n' "$*" >&2; exit 2; }
HERE="$(cd "$(dirname "$0")" && pwd)"

# Drop aiter configuration inherited from other launchers (as evaluation/launch_server_flash.sh does); an
# AITER_JIT_DIR given by the caller is kept (JIT cache elsewhere when /opt is read-only). aiter derives the
# meta / asm dirs from AITER_ROOT.
for name in ${!AITER_CONFIG_@}; do unset "$name"; done
unset SGLANG_SRC AITER_SRC AITER_COMPAT_OVERLAY BEST_CONFIG LOAD_BEST_CONFIG
unset AITER_JIT_DIR AITER_META_DIR AITER_ASM_DIR AITER_TUNED_CONFIGS_JSON
[[ -z "$_USER_JIT_DIR" ]] || export AITER_JIT_DIR="$_USER_JIT_DIR"
unset HIPBLASLT_TUNING_OVERRIDE_FILE CK_DIR HIP_KITTENS_DIR SGLANG_MEGA_EP_AITER_SRC

ROLE="${ROLE:-prefill}"
case "$ROLE" in
  prefill) MEMFRAC="${MEMFRAC:-0.89}" ;;
  decode) MEMFRAC="${MEMFRAC:-0.80}" ;;
  *) die "ROLE must be prefill or decode (got $ROLE)" ;;
esac
# Chunk size. A PD prefill server (ROLE=prefill with --disaggregation-mode prefill) takes 48K-token chunks: 12K rows per
# GPU under CP4, so MegaMoE needs 16384 local tokens. Against 16K on pure prefill: 32K-prompt prefill +18%, Scenario 2
# (64K, cache 0.85) +17% at concurrency 16, which then meets the TTFT SLO (P50 1.39 s vs 1.75 s); KV -3%.
# Everything else keeps 16K: a ROLE=prefill server without PD also decodes, and each prefill step stalls the running
# decodes for its whole duration (~3x longer with 48K; mixed load not measured); ROLE=decode has no CP, so every GPU
# runs attention on the whole chunk.
PD_PREFILL=0
for ((i = 1; i <= $#; i++)); do
  a="${!i}"; j=$((i + 1))
  if [[ "$a" == --disaggregation-mode=prefill ]] || [[ "$a" == --disaggregation-mode && "${!j:-}" == prefill ]]; then
    PD_PREFILL=1
  fi
done
if [[ "$ROLE" == prefill && "$PD_PREFILL" == 1 ]]; then CHUNK_DEFAULT=49152 MEGA_LOCAL_DEFAULT=16384
else CHUNK_DEFAULT=16384 MEGA_LOCAL_DEFAULT=8192; fi
DEVS="${DEVS:-0,1,2,3}"
NUMA="${NUMA:-0}"
PORT="${PORT:-30001}"
HOST="${HOST:-127.0.0.1}"
MODEL="${MODEL:-/models/DeepSeek-V4.1-Flash}"
MAXRUN="${MAXRUN:-136}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-$CHUNK_DEFAULT}"
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-$CHUNKED_PREFILL_SIZE}"
MEGA_LOCAL_TOKENS="${MEGA_LOCAL_TOKENS:-$MEGA_LOCAL_DEFAULT}"
GRAPH="${GRAPH:-decode_only}"
RADIX="${RADIX:-on}"
AITER_MEGATP_ROOT="${AITER_MEGATP_ROOT:-/opt/aiter-megatp}"
PYTHON_BIN="${PYTHON_BIN:-/opt/venv-megatp/bin/python}"
SGLANG_ROOT="${SGLANG_ROOT:-$(cd "$HERE/.." && pwd)}"

if [[ "${SGLANG_LAUNCHER_DRY_RUN:-0}" != 1 ]]; then
  [[ -f "$MODEL/config.json" ]] || die "missing model: $MODEL"
  [[ -x "$PYTHON_BIN" ]] || die "missing $PYTHON_BIN (run setup_aiter_megatp.sh)"
fi
[[ -d "$AITER_MEGATP_ROOT/aiter/ops/flydsl/kernels/mega_moe_tp_gfx942" ]] \
  || die "$AITER_MEGATP_ROOT has no MegaMoE TP kernels (run setup_aiter_megatp.sh)"
[[ -f "$SGLANG_ROOT/python/sglang/srt/layers/moe/mega_moe_gfx942.py" ]] \
  || die "$SGLANG_ROOT has no MegaMoE integration (needs dsv41-flash-gfx942 with layers/moe/mega_moe_gfx942.py)"

# ---- process environment --------------------------------------------------------------------------------------------
export GPU_ARCHS=gfx942 PYTORCH_ROCM_ARCH=gfx942
export HIP_FORCE_DEV_KERNARG=1 TORCH_BLAS_PREFER_HIPBLASLT=1 TRITON_HIP_USE_NEW_STREAM_PIPELINE=1
export RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 AITER_USE_SYSTEM_TRITON=1
export AITER_ROOT="$AITER_MEGATP_ROOT"
export PYTHONPATH="$AITER_MEGATP_ROOT:$SGLANG_ROOT/python"
export TRITON_CACHE_AUTOTUNING="${TRITON_CACHE_AUTOTUNING:-1}"
export SGLANG_NUMA_BIND_V2="${SGLANG_NUMA_BIND_V2:-0}"   # 0: no numactl in the container
export HIP_VISIBLE_DEVICES="$DEVS" CUDA_VISIBLE_DEVICES="$DEVS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False PYTORCH_ALLOC_CONF=expandable_segments:False
export PYTHONDONTWRITEBYTECODE=1 AITER_CONFIG_STAMP=2 AITER_REBUILD=0

# ---- the guide's gfx942 kernel switches (evaluation/launch_server_flash.sh), minus its TP8-layout ones ------------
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

# ---- this branch's TP4 optimizations (block-32 FP8 GEMM, BF16 weight cache, sparse attention head groups, wo_a) ----
export SGLANG_OPT_HIP_BLOCK32_FP8_GEMM=1 SGLANG_OPT_HIP_BLOCK_FP8_BF16=1 SGLANG_OPT_HIP_WO_A_W8A16=1
export SGLANG_GFX942_HIP_SPARSE_PREFILL_HEAD_GROUPS=1 SGLANG_GFX942_HIP_SPARSE_SPLITK_HEAD_GROUPS=1
export SGLANG_GFX942_HIP_SPARSE_HG_ONE_LAUNCH=1

# ---- prefill-CP switches (fused attention combine, shared MLA KV gather + dim-split PV, early embedding, engram RS,
# host-built tail layout, last-row logits, one-launch indexer query quant, one RoPE table for all layers) ------------
# Same numerics as without them (bit-exact or BF16 last-bit differences); the CP ones are inert for ROLE=decode, where
# the shared RoPE table still frees memory for KV. FUSED_COMPRESS is a different (non-CP TP path) compressor order,
# so it can be turned off on its own: SGLANG_DSV41_HIP_PREFILL_CP_FUSED_COMPRESS=0.
export SGLANG_GFX942_HIP_SPARSE_PREFILL_FUSED_COMBINE=1 SGLANG_GFX942_HIP_SPARSE_MLA_SHARE=1
export SGLANG_GFX942_HIP_SPARSE_MLA_SHARE_DSPLIT=1
export SGLANG_DSV41_HIP_PREFILL_CP_EARLY_EMBED=1 SGLANG_GFX942_ENGRAM_CP_RS=1
export SGLANG_DSV41_HIP_PREFILL_CP_HOST_TAIL=1 SGLANG_DSV41_HIP_PREFILL_CP_LAST_ROWS=1
export SGLANG_GFX942_FP8_MQA_EXACT_Q=1 SGLANG_GFX942_ROPE_CACHE_SHARE=1
export SGLANG_DSV41_HIP_PREFILL_CP_FUSED_COMPRESS="${SGLANG_DSV41_HIP_PREFILL_CP_FUSED_COMPRESS:-1}"

# ---- MegaMoE TP -----------------------------------------------------------------------------------------------------
export SGLANG_AMD_USE_FLYDSL_MEGA_MOE=1 SGLANG_GFX942_MEGA_MOE=tp
export SGLANG_MEGA_TP_AITER_SRC="$AITER_MEGATP_ROOT"
export SGLANG_GFX942_MEGA_TP_DECODE_AR=1 SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT=1 SGLANG_GFX942_MEGA_TP_W2H_ONLY=1
export SGLANG_GFX942_MEGA_MOE_MAX_LOCAL_TOKENS="$MEGA_LOCAL_TOKENS"
export MORI_SHMEM_HEAP_SIZE="${MORI_SHMEM_HEAP_SIZE:-16G}"

CP_ARGS=()
if [[ "$ROLE" == prefill ]]; then
  export SGLANG_DSV41_HIP_PREFILL_CP=1
  CP_ARGS=(--enable-prefill-cp --attn-cp-size 4 --cp-strategy interleave --enable-cp-decode-attn-tp)
else
  unset SGLANG_DSV41_HIP_PREFILL_CP
fi
case "$GRAPH" in
  decode_only) GRAPH_ARGS=(--cuda-graph-backend-decode full --cuda-graph-backend-prefill disabled) ;;
  off) GRAPH_ARGS=(--disable-cuda-graph) ;;
  *) die "GRAPH must be decode_only or off" ;;
esac
RADIX_ARGS=()
case "$RADIX" in off) RADIX_ARGS=(--disable-radix-cache) ;; on) ;; *) die "RADIX must be on or off" ;; esac

# Bounded replay is passed explicitly: SGLang turns it off by default under prefill CP and in PD mode on ROCm.
CMD=("$PYTHON_BIN" -m sglang.launch_server
  --model-path "$MODEL" --trust-remote-code --tp 4 --ep-size 1
  "${GRAPH_ARGS[@]}" "${RADIX_ARGS[@]}" "${CP_ARGS[@]}"
  --moe-a2a-backend megamoe
  --json-model-override-args '{"language_model_only": true}'
  --max-running-requests "$MAXRUN" --chunked-prefill-size "$CHUNKED_PREFILL_SIZE" --max-prefill-tokens "$MAX_PREFILL_TOKENS"
  --mem-fraction-static "$MEMFRAC" --disable-shared-experts-fusion
  --moe-runner-backend auto --reasoning-parser auto --tool-call-parser auto
  --host "$HOST" --port "$PORT" --numa-node "$NUMA" "$NUMA" "$NUMA" "$NUMA"
  --enable-decoder-swa-bounded-replay "$@")

if [[ "${SGLANG_LAUNCHER_DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${CMD[@]}"; echo
  env | grep -E '^(SGLANG_|AITER_|MORI_|HIP_|PYTHON|FLYDSL_|TRITON_|TORCH_|PYTORCH_|NCCL_|GPU_ARCHS|GPTOSS_|ROCM_|HSA_|RAY_)' | sort
  exit 0
fi
printf '[dsv41-megamoe] role=%s devices=%s port=%s memfrac=%s aiter=%s sglang=%s\n' \
  "$ROLE" "$DEVS" "$PORT" "$MEMFRAC" "$AITER_MEGATP_ROOT" "$SGLANG_ROOT" >&2
exec "${CMD[@]}"
