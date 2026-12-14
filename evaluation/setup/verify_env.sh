#!/usr/bin/env bash
# Sanity checks inside the test container after setup_env.sh (needs the GPUs mapped in).
# Usage: bash <repo>/setup/verify_env.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
set -uo pipefail
fail=0
ok()  { echo "  OK   $*"; }
bad() { echo "  FAIL $*"; fail=1; }

echo "== versions"
python3 - <<'PY' || fail=1
import importlib.metadata as m, sys
print("  python", sys.version.split()[0])
for p in ["torch", "triton", "amd-aiter", "sglang", "sglang-kernel", "flydsl",
          "fast_hadamard_transform", "transformers", "xgrammar"]:
    try: print(f"  {p:24s} {m.version(p)}")
    except Exception as e: print(f"  {p:24s} MISSING ({e})")
PY

echo "== source commits"
for spec in "/opt/sglang 3a2925fee" "/opt/aiter 2f8175a13" "/opt/sglang-dev 3a2925fee"; do
  set -- $spec
  [[ -d $1 ]] || { echo "  --   $1 not present"; continue; }
  h=$(git -C "$1" rev-parse HEAD 2>/dev/null)
  if [[ $h == $2* ]]; then ok "$1 @ ${h:0:10} ($(git -C "$1" status --short | wc -l) modified files from patches)"
  elif git -C "$1" merge-base --is-ancestor "$2" HEAD 2>/dev/null; then
    ok "$1 @ ${h:0:10} ($(git -C "$1" rev-parse --abbrev-ref HEAD)), a branch on top of $2"
  else bad "$1 @ ${h:0:10}, expected $2 or a branch on top of it"; fi
done

echo "== imports and GPUs"
python3 - <<'PY' || fail=1
import torch
n = torch.cuda.device_count()
print(f"  torch {torch.__version__} hip {torch.version.hip} devices {n}")
assert n > 0, "no GPU visible (check --device=/dev/kfd --device=/dev/dri)"
print("  arch", torch.cuda.get_device_properties(0).gcnArchName)
import aiter, sgl_kernel, fast_hadamard_transform, flydsl  # noqa: F401
import sglang
print("  aiter from", aiter.__file__)
print("  sglang from", sglang.__file__)
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
torch.testing.assert_close((x @ x).float(), x.float() @ x.float(), atol=2.0, rtol=5e-2)
print("  bf16 matmul OK")
PY

echo "== prefill validation (WITH_MEGATP=1): FlyDSL 0.5.3 + MegaMoE TP tree"
if [[ -d /opt/aiter-megatp ]]; then
  h=$(git -C /opt/aiter-megatp rev-parse HEAD 2>/dev/null)
  [[ $h == 30f5a30c5* ]] && ok "/opt/aiter-megatp @ ${h:0:10}" || bad "/opt/aiter-megatp @ ${h:0:10}, expected 30f5a30c5"
  PYTHONPATH=/opt/flydsl053:/opt/aiter:/opt/sglang/python SGLANG_GFX942_MEGA_MOE=tp \
  SGLANG_MEGA_TP_AITER_SRC=/opt/aiter-megatp python3 - <<'PY' 2>&1 | grep -v '^\[aiter\]' || fail=1
import flydsl
assert flydsl.__version__ == "0.5.3", flydsl.__version__
print("  flydsl", flydsl.__version__, "from", flydsl.__file__)
from sglang.srt.layers.moe import mega_moe_gfx942 as m
print("  MegaMoE TP kernels:", m.load_tp().__name__)
PY
else
  echo "  --   /opt/aiter-megatp not present (WITH_MEGATP=0)"
fi

echo "== launcher dry run"
SGLANG_LAUNCHER_DRY_RUN=1 bash "$HERE/../launch_server_flash.sh" >/dev/null \
  && ok "launch_server_flash.sh resolves" || bad "launch_server_flash.sh dry run"
if [[ -f /opt/scripts/server_dsv41flash_tp4_cp_megamoe.sh ]]; then
  SGLANG_LAUNCHER_DRY_RUN=1 bash /opt/scripts/server_dsv41flash_tp4_cp_megamoe.sh >/dev/null \
    && ok "server_dsv41flash_tp4_cp_megamoe.sh resolves" || bad "server_dsv41flash_tp4_cp_megamoe.sh dry run"
fi

[[ $fail == 0 ]] && echo "ALL CHECKS PASSED" || { echo "SOME CHECKS FAILED"; exit 1; }
