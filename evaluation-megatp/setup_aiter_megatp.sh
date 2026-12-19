#!/usr/bin/env bash
# Install the mega-tp based AITER next to the existing environment, without changing it.
# Run as root inside the container prepared by evaluation/setup/setup_env.sh:
#   bash <repo>/evaluation-megatp/setup_aiter_megatp.sh 2>&1 | tee setup_aiter_megatp.log
#
# Result:
#   /opt/aiter-megatp   AITER branch dsv41-flash-gfx942-megatp (+ CK submodule)
#   /opt/venv-megatp    venv on system Python with --system-site-packages, plus
#                       flydsl==0.5.3 and amd-mori==1.2.5 (the versions this AITER pins)
# Left as is: /opt/aiter, /opt/sglang, /opt/scripts and the system site-packages
# (FlyDSL 0.4.0 stays there). Rollback = launch with the evaluation/ launchers as before.
#
# Re-runnable: finished steps are skipped. Overridable environment variables:
#   AITER_MEGATP_REPO / AITER_MEGATP_COMMIT   code version (defaults below)
#   AITER_MEGATP_ROOT (/opt/aiter-megatp)     VENV_MEGATP (/opt/venv-megatp)
#   BASE_PY (/usr/bin/python3)                interpreter the venv is created from
set -euo pipefail

AITER_MEGATP_REPO="${AITER_MEGATP_REPO:-https://github.com/bozha1115/aiter.git}"
AITER_MEGATP_BRANCH="${AITER_MEGATP_BRANCH:-dsv41-flash-gfx942-megatp}"
AITER_MEGATP_COMMIT="${AITER_MEGATP_COMMIT:-a8386c5f132761e9896ec636227341a46a9bb101}"
AITER_MEGATP_ROOT="${AITER_MEGATP_ROOT:-/opt/aiter-megatp}"
VENV_MEGATP="${VENV_MEGATP:-/opt/venv-megatp}"
BASE_PY="${BASE_PY:-/usr/bin/python3}"
FLYDSL_VERSION="${FLYDSL_VERSION:-0.5.3}"
MORI_VERSION="${MORI_VERSION:-1.2.5}"
export PIP_ROOT_USER_ACTION=ignore

step() { echo; echo "========== $* =========="; }
die() { printf 'FATAL: %s\n' "$*" >&2; exit 2; }

[[ -x "$BASE_PY" ]] || die "missing $BASE_PY (run evaluation/setup/setup_env.sh first)"
"$BASE_PY" -c 'import torch, triton' 2>/dev/null || die "$BASE_PY has no torch/triton (run evaluation/setup/setup_env.sh first)"

step "1/3 AITER ${AITER_MEGATP_BRANCH} @ ${AITER_MEGATP_COMMIT:0:9} -> ${AITER_MEGATP_ROOT}"
if [[ ! -d "$AITER_MEGATP_ROOT/.git" ]]; then
  git clone --branch "$AITER_MEGATP_BRANCH" "$AITER_MEGATP_REPO" "$AITER_MEGATP_ROOT"
fi
git -C "$AITER_MEGATP_ROOT" fetch -q origin "$AITER_MEGATP_BRANCH" || true
git -C "$AITER_MEGATP_ROOT" checkout -q "$AITER_MEGATP_COMMIT"
git -C "$AITER_MEGATP_ROOT" submodule update --init 3rdparty/composable_kernel
git -C "$AITER_MEGATP_ROOT" log -1 --format='  %h %s'
git -C "$AITER_MEGATP_ROOT" submodule status 3rdparty/composable_kernel

step "2/3 venv ${VENV_MEGATP} (system site-packages + FlyDSL ${FLYDSL_VERSION} + amd-mori ${MORI_VERSION})"
if [[ ! -x "$VENV_MEGATP/bin/python" ]]; then
  "$BASE_PY" -m venv --system-site-packages "$VENV_MEGATP"
fi
# --no-deps: everything else (torch, triton, sglang deps) comes from the system site-packages.
# pip reports "Can't uninstall 'flydsl'" for the system 0.4.0: expected, the system copy
# is left alone and the venv's 0.5.3 shadows it.
"$VENV_MEGATP/bin/python" -m pip install --no-cache-dir --no-deps \
  "flydsl==${FLYDSL_VERSION}" "amd-mori==${MORI_VERSION}"

step "3/3 import check"
PYTHONPATH="$AITER_MEGATP_ROOT" "$VENV_MEGATP/bin/python" - "$AITER_MEGATP_ROOT" <<'PY'
import importlib.metadata as m, os, sys
root = os.path.realpath(sys.argv[1])
import aiter, flydsl  # noqa: F401
from aiter.ops.flydsl import a16wmix_fused_moe  # noqa: F401
assert os.path.realpath(aiter.__file__).startswith(root + os.sep), f"aiter imported from {aiter.__file__}"
print("  aiter ", aiter.__file__)
print("  flydsl", m.version("flydsl"))
PY
echo
echo "Done. JIT modules build on first launch into ${AITER_MEGATP_ROOT}/aiter/jit (first start is slow)."
echo "Next: bash $(cd "$(dirname "$0")" && pwd)/verify_aiter_megatp.sh"
