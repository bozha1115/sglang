#!/usr/bin/env bash
# DeepSeek-V4.1-Flash 1P1D MoRI RDMA 启动包装脚本（基于 launch_server_flash.sh）
#
# 用法：
#   Prefill 节点：
#     ROLE=prefill ./launch_pd_mori_flash.sh
#   Decode 节点：
#     ROLE=decode ./launch_pd_mori_flash.sh
#   只检查解析后的命令和环境变量（不占用 GPU）：
#     SGLANG_LAUNCHER_DRY_RUN=1 ROLE=prefill ./launch_pd_mori_flash.sh
#
# 可覆盖变量（括号内为默认值）：
#   ROLE                必填：prefill | decode
#   IB_DEVICES          (bnxt_re0,bnxt_re1)  传 "auto" 则自动发现所有 ACTIVE 的 bnxt_re* 设备
#   IB_PREFIX           (bnxt_re)            IB_DEVICES=auto 时的设备前缀过滤
#   MORI_IB_GID_INDEX   (3)                  RoCEv2 可路由 GID index（对应 Mooncake 的 MC_GID_INDEX）
#   MORI_GPU_ARCHS      (gfx942)             MI325X 架构
#   BOOTSTRAP_PORT      (8998)               仅 ROLE=prefill 生效
#   HOST                (0.0.0.0)
#   PORT                (30000)
#   MEMFRAC             (0.80)               可按 P/D 分别覆写（如 Decode 用 0.85）
#   DATA_IP             (空)                 多网卡环境下显式绑定数据面 IP
#   DATA_NIC            (空)                 多网卡环境下显式绑定数据面网卡名（GLOO/MORI/SGLANG）
#   NCCL_IB_DISABLE     (未设置)             单机 TP8 节点若遇 NCCL 建链卡住可设 NCCL_IB_DISABLE=1
#
# 其余模型/算子参数（MODEL、MAXRUN、CHUNKED_PREFILL_SIZE、RADIX、EXTRA_ARGS 等）均透传给 launch_server_flash.sh。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
die() { printf 'FATAL: %s\n' "$*" >&2; exit 2; }

ROLE="${ROLE:-}"
[[ "$ROLE" == "prefill" || "$ROLE" == "decode" ]] || die "ROLE must be 'prefill' or 'decode' (got '${ROLE}')"

IB_PREFIX="${IB_PREFIX:-bnxt_re}"
IB_DEVICES="${IB_DEVICES:-bnxt_re0,bnxt_re1}"
if [[ "$IB_DEVICES" == "auto" ]]; then
  IB_DEVICES="$(
    for d in /sys/class/infiniband/"${IB_PREFIX}"*; do
      [[ -e "$d" ]] || continue
      n="$(basename "$d")"
      s="$(cat "$d/ports/1/state" 2>/dev/null || true)"
      [[ "$s" == *ACTIVE* ]] && echo "$n"
    done | sort -V | paste -sd,
  )"
  [[ -n "$IB_DEVICES" ]] || die "no ACTIVE RDMA devices matching '${IB_PREFIX}*'"
fi

# 清理 Mooncake 专属变量及 MoRI 不支持的 staging buffer 开关
unset MC_GID_INDEX MC_DISABLE_HIP MC_FORCE_TCP SGLANG_DISAGG_STAGING_BUFFER

export MORI_IB_GID_INDEX="${MORI_IB_GID_INDEX:-3}"
export MORI_GPU_ARCHS="${MORI_GPU_ARCHS:-gfx942}"
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT="${SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT:-1800}"
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT="${SGLANG_DISAGGREGATION_WAITING_TIMEOUT:-1800}"

if [[ -n "${DATA_IP:-}" ]]; then
  export SGLANG_HOST_IP="$DATA_IP"
  export HOST_IP="$DATA_IP"
fi
if [[ -n "${DATA_NIC:-}" ]]; then
  export SGLANG_LOCAL_IP_NIC="$DATA_NIC"
  export GLOO_SOCKET_IFNAME="$DATA_NIC"
  export MORI_SOCKET_IFNAME="$DATA_NIC"
fi

# 正式启动前校验 mori 包是否已安装（DRY_RUN 模式跳过）
if [[ "${SGLANG_LAUNCHER_DRY_RUN:-0}" != "1" ]]; then
  PY="${PYTHON_BIN:-$(command -v python3)}"
  "$PY" -c "from mori.io import IOEngine, BackendType" >/dev/null 2>&1 || \
    die "Python package 'mori' is not installed in ${PY}. Install mori before launching."
fi

export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-30000}"
export MEMFRAC="${MEMFRAC:-0.80}"

PD_ARGS=(
  --disaggregation-mode "$ROLE"
  --disaggregation-transfer-backend mori
  --disaggregation-ib-device "$IB_DEVICES"
)
if [[ "$ROLE" == "prefill" ]]; then
  PD_ARGS+=(--disaggregation-bootstrap-port "${BOOTSTRAP_PORT:-8998}")
fi

printf '[dsv41-flash-pd-mori] role=%s ib=%s gid=%s arch=%s host=%s:%s memfrac=%s\n' \
  "$ROLE" "$IB_DEVICES" "$MORI_IB_GID_INDEX" "$MORI_GPU_ARCHS" "$HOST" "$PORT" "$MEMFRAC" >&2

exec "$SCRIPT_DIR/launch_server_flash.sh" "${PD_ARGS[@]}" "$@"
