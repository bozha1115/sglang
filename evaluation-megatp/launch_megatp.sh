#!/usr/bin/env bash
# Run an existing launcher against the mega-tp AITER instead of /opt/aiter.
#
# Usage: [VAR=value ...] bash launch_megatp.sh [launcher] [extra sglang args]
#   launcher defaults to evaluation/launch_server_flash.sh (TP8, the guide's launcher).
#   Any launcher that pins AITER_ROOT=/opt/aiter and honours PYTHON_BIN works, e.g.
#   evaluation/setup/opt_scripts/server_dsv41flashptpc_tp4.sh.
#   All launcher variables (PORT, DEVS, MEMFRAC, ..., SGLANG_LAUNCHER_DRY_RUN=1) pass through.
#
# The launcher file is not modified. Only its "AITER_ROOT=/opt/aiter" line is replaced
# while it runs, and PYTHON_BIN defaults to the mega-tp venv. Everything else is
# unchanged: launch args, env vars and the SGLang tree. So results are directly
# comparable with the same launcher on /opt/aiter.
#
#   AITER_MEGATP_ROOT (/opt/aiter-megatp)   PYTHON_BIN (/opt/venv-megatp/bin/python)
#   AITER_JIT_DIR: unset = JIT modules live in $AITER_MEGATP_ROOT/aiter/jit, separate
#   from /opt/aiter's. If you set it, do not share it with an /opt/aiter run.
set -euo pipefail

die() { printf 'FATAL: %s\n' "$*" >&2; exit 2; }
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

LAUNCHER="$REPO/evaluation/launch_server_flash.sh"
if [[ $# -gt 0 && "$1" != -* ]]; then LAUNCHER="$1"; shift; fi
[[ -f "$LAUNCHER" ]] || die "missing launcher $LAUNCHER"

AITER_MEGATP_ROOT="${AITER_MEGATP_ROOT:-/opt/aiter-megatp}"
export PYTHON_BIN="${PYTHON_BIN:-/opt/venv-megatp/bin/python}"
[[ -d "$AITER_MEGATP_ROOT/aiter" ]] || die "missing $AITER_MEGATP_ROOT (run setup_aiter_megatp.sh)"
[[ -x "$PYTHON_BIN" ]] || die "missing $PYTHON_BIN (run setup_aiter_megatp.sh)"
[[ -f "$AITER_MEGATP_ROOT/aiter/ops/flydsl/kernels/moe_2stage_a16wmix_dsv41/gemm1.py" ]] \
  || die "$AITER_MEGATP_ROOT is not the dsv41-flash-gfx942-megatp AITER"

n=$(grep -c '^AITER_ROOT=/opt/aiter$' "$LAUNCHER" || true)
[[ "$n" == 1 ]] || die "$LAUNCHER: expected exactly one 'AITER_ROOT=/opt/aiter' line, found $n"

echo "launch_megatp: $(basename "$LAUNCHER") with AITER_ROOT=$AITER_MEGATP_ROOT PYTHON_BIN=$PYTHON_BIN" >&2
exec bash <(sed "s|^AITER_ROOT=/opt/aiter\$|AITER_ROOT=${AITER_MEGATP_ROOT}|" "$LAUNCHER") "$@"
