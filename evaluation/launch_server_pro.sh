#!/usr/bin/env bash
# DeepSeek-V4-Pro-0813 服务：8 × MI325X（gfx942），TP8 / EP1，MXFP4 专家走 aiter gfx942 A16WMIX MoE，DSpark 投机解码。
# 配置说明见 dsv4-pro-0813-evaluation-guide.md §3。
#
# 用法：[VAR=value ...] ./launch_server_pro.sh [额外的 sglang 参数]
# 查看最终生效的命令和环境变量（不占用 GPU）：SGLANG_LAUNCHER_DRY_RUN=1 ./launch_server_pro.sh
#
# 可覆盖的变量（括号内为默认值）：
#   MODEL (/models/DeepSeek-V4-Pro-0813)   HOST (127.0.0.1)   PORT (30000)
#   MEM_FRAC (0.90)
#   DSPARK (1) | 0              DSpark 投机解码；草稿层是 checkpoint 自带的 mtp.0.*，从 MODEL 自动加载
#   DSPARK_GAMMA (空)           每步草稿 token 数；空 = checkpoint 的 dspark_block_size（5）
#   PYTHON_BIN (python3)
#
# 需要的代码：SGLang 包含 "DSv4-Pro gfx942" 两个提交（本分支 6da5f64196 起），
# AITER 2f8175a13 + setup/patches/aiter-0001（Pro A16WMIX 分发门控和 tile 表）。
#
# 不要改成 SGLANG_DSV4_FP4_DEQUANT=1 + --moe-runner-backend auto（aiter FP8 block-scale MoE）：
# 那条路径会丢掉 swiglu_limit=10，每 1000 个 token 约出现 1 个乱码 token。
set -euo pipefail

die() { printf 'FATAL: %s\n' "$*" >&2; exit 2; }

MODEL="${MODEL:-/models/DeepSeek-V4-Pro-0813}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
MEM_FRAC="${MEM_FRAC:-0.90}"
DSPARK="${DSPARK:-1}"
DSPARK_GAMMA="${DSPARK_GAMMA:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SGLANG_LAUNCHER_DRY_RUN="${SGLANG_LAUNCHER_DRY_RUN:-0}"
[[ "$DSPARK" == 0 || "$DSPARK" == 1 ]] || die "DSPARK must be 0 or 1 (got $DSPARK)"
if [[ "$SGLANG_LAUNCHER_DRY_RUN" == 0 ]]; then
  [[ -f "$MODEL/config.json" ]] || die "missing config.json in model directory: $MODEL"
fi

export PYTHONPATH=/opt/aiter:/opt/sglang/python
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export SGLANG_USE_AITER=1

# ---- MoE：MXFP4 专家保持 FP4，走 A16WMIX（kernel 内执行 swiglu_limit 截断）-----
export SGLANG_DSV4_FP4_DEQUANT=0 SGLANG_GFX942_MXFP4_INT4=false
export SGLANG_USE_AITER_MOE_GU_ITLV=0
# 加载时做 exact a16w4 preshuffle；Pro 开关同时控制 aiter 分发和 sglang 加载，两处必须一致
export AITER_GFX942_DSV41_EXACT_MXFP4_A16W4_EP1=1
export AITER_GFX942_DSV4_PRO_A16WMIX=1
# A16WMIX 两个 GEMM 的激活都用 FP8（gfx942 默认值，这里显式写出）
export AITER_A16WMIX_FP8="${AITER_A16WMIX_FP8:-1}" AITER_A16WMIX_FP8_S2="${AITER_A16WMIX_FP8_S2:-1}"

# ---- 稠密 128x128 block-FP8 GEMM 走 CK -----------------------------------------
# aiter Triton 对 Pro 的 decode 形状（K=7168 的 wq_a+wkv、共享专家 w13）没有调优配置，
# 实测比 CK 慢 15-30 倍；prefill 形状 CK 不比 Triton 慢。
export SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK="${SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK:-1}"

# ---- 注意力 / indexer ------------------------------------------------------------
export SGLANG_OPT_USE_FUSED_QK_NORM_ROPE=0
export SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE=1
export SGLANG_HACK_FLASHMLA_BACKEND=triton
# FlyDSL FP4 indexer 需要 gfx950 指令，gfx942 改走 Triton
export SGLANG_DSV41_TRITON_FP4_INDEXER=1 SGLANG_HIP_FP4_INDEXER_ROWGROUP=0

SPEC_ARGS=()
if [[ "$DSPARK" == 1 ]]; then
  # 草稿层 MoE 走 Triton；不要开 SGLANG_DSV41_DSPARK_DRAFT_INT4，它在 Pro 上算错
  SPEC_ARGS=(--speculative-algorithm DSPARK --speculative-moe-runner-backend triton)
  [[ -z "$DSPARK_GAMMA" ]] || SPEC_ARGS+=(--speculative-dspark-block-size "$DSPARK_GAMMA")
fi

# context 135168 = 128K 输入 + 2K 输出 + 余量
CMD=("$PYTHON_BIN" -m sglang.launch_server
  --model-path "$MODEL" --served-model-name deepseek-v4-pro
  --host "$HOST" --port "$PORT"
  --tp 8 --context-length 135168
  --chunked-prefill-size 8192 --enable-mixed-chunk
  --max-running-requests 32 --mem-fraction-static "$MEM_FRAC"
  --kv-cache-dtype fp8_e4m3
  --cuda-graph-max-bs-decode 32 --cuda-graph-backend-prefill disabled
  --enable-cache-report --watchdog-timeout 3600
  --moe-runner-backend aiter
  "${SPEC_ARGS[@]}" "$@")

if [[ "$SGLANG_LAUNCHER_DRY_RUN" == 1 ]]; then
  env | grep -E '^(SGLANG_|AITER_|PYTHONPATH=)' | sort
  printf '%q ' "${CMD[@]}"; echo
  exit 0
fi
printf '[dsv4-pro-tp8] model=%s host=%s port=%s dspark=%s mem_frac=%s\n' "$MODEL" "$HOST" "$PORT" "$DSPARK" "$MEM_FRAC"
exec "${CMD[@]}"
