#!/usr/bin/env bash
# Sanity checks after setup_aiter_megatp.sh (needs the GPUs mapped in).
# Usage: bash <repo>/evaluation-megatp/verify_aiter_megatp.sh
set -uo pipefail
AITER_MEGATP_ROOT="${AITER_MEGATP_ROOT:-/opt/aiter-megatp}"
VENV_MEGATP="${VENV_MEGATP:-/opt/venv-megatp}"
AITER_MEGATP_COMMIT="${AITER_MEGATP_COMMIT:-2020cbf72975e7d92b1d454c35020695322f4fc6}"
CK_COMMIT=f93c029e09f67c983696eecac8e0e0350f3dbb54
fail=0
ok()  { echo "  OK   $*"; }
bad() { echo "  FAIL $*"; fail=1; }

echo "== mega-tp AITER"
h=$(git -C "$AITER_MEGATP_ROOT" rev-parse HEAD 2>/dev/null)
[[ $h == "$AITER_MEGATP_COMMIT" ]] && ok "$AITER_MEGATP_ROOT @ ${h:0:10}" \
  || bad "$AITER_MEGATP_ROOT @ ${h:0:10}, expected ${AITER_MEGATP_COMMIT:0:10}"
d=$(git -C "$AITER_MEGATP_ROOT" status --short --untracked-files=no | wc -l)
[[ $d == 0 ]] && ok "no modified tracked files" || bad "$d modified tracked files"
ck=$(git -C "$AITER_MEGATP_ROOT/3rdparty/composable_kernel" rev-parse HEAD 2>/dev/null)
[[ $ck == "$CK_COMMIT" ]] && ok "CK submodule @ ${ck:0:10}" || bad "CK submodule @ ${ck:0:10}, expected ${CK_COMMIT:0:10}"

echo "== old environment kept for rollback"
[[ -d /opt/aiter/aiter ]] && ok "/opt/aiter present @ $(git -C /opt/aiter rev-parse --short=9 HEAD 2>/dev/null)" \
  || bad "/opt/aiter missing"
/usr/bin/python3 -c 'import importlib.metadata as m; v=m.version("flydsl"); print("  OK   system flydsl", v)' \
  || bad "system flydsl missing"

echo "== mega-tp venv: versions, imports, GPU"
PYTHONPATH="$AITER_MEGATP_ROOT" "$VENV_MEGATP/bin/python" - "$AITER_MEGATP_ROOT" <<'PY' || fail=1
import importlib.metadata as m, os, sys
root = os.path.realpath(sys.argv[1])
for p in ["torch", "triton", "flydsl", "amd-mori"]:
    print(f"  {p:10s} {m.version(p)}")
assert m.version("flydsl") == "0.5.3", "flydsl must be 0.5.3 in the mega-tp venv"
import torch
n = torch.cuda.device_count()
assert n > 0, "no GPU visible"
print(f"  devices {n} arch {torch.cuda.get_device_properties(0).gcnArchName}")
import aiter
assert os.path.realpath(aiter.__file__).startswith(root + os.sep), f"aiter imported from {aiter.__file__}"
from aiter.ops.flydsl import a16wmix_fused_moe  # noqa: F401
from aiter.ops.flydsl.kernels import moe_2stage_a16wmix_dsv41  # noqa: F401
from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import *  # noqa: F401,F403
from aiter.ops.flydsl.mega_moe_tp_gfx942 import MODELS, MegaMoeTPGfx942  # noqa: F401  (w2h-v3 kernels)
print("  OK   aiter", aiter.__file__)
PY

echo
[[ $fail == 0 ]] && echo "ALL OK" || { echo "SOME CHECKS FAILED"; exit 1; }
