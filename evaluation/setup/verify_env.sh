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
# Expected commits follow setup_env.sh's SGLANG_COMMIT / AITER_COMMIT when they are set (Pro guide §2).
SGLANG_EXPECT="${SGLANG_COMMIT:-3a2925fee}"; SGLANG_EXPECT="${SGLANG_EXPECT:0:9}"
AITER_EXPECT="${AITER_COMMIT:-2f8175a13}"; AITER_EXPECT="${AITER_EXPECT:0:9}"
for spec in "/opt/sglang $SGLANG_EXPECT" "/opt/aiter $AITER_EXPECT"; do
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

echo "== prefill validation: isolated FlyDSL + M25 sources (WITH_MEGATP=0 skips)"
MEGATP_AITER_SRC="${MEGATP_AITER_SRC:-/opt/aiter-megatp-m25}"
MEGATP_AITER_EXPECT="${MEGATP_AITER_COMMIT:-30f5a30c5b9897bd5057a8182fe1a0539fc16620}"
FLYDSL053_VERSION="${FLYDSL053_VERSION:-0.5.3}"
if [[ "${WITH_MEGATP:-1}" == 1 ]]; then
  h=$(git -C "$MEGATP_AITER_SRC" rev-parse HEAD 2>/dev/null)
  [[ $h == "$MEGATP_AITER_EXPECT"* ]] && ok "$MEGATP_AITER_SRC @ ${h:0:10}" \
    || bad "$MEGATP_AITER_SRC @ ${h:0:10}, expected $MEGATP_AITER_EXPECT (run setup_env.sh or use WITH_MEGATP=0)"
  PYTHONPATH=/opt/flydsl053:/opt/aiter:/opt/sglang/python SGLANG_GFX942_MEGA_MOE=tp \
  SGLANG_MEGA_TP_AITER_SRC="$MEGATP_AITER_SRC" python3 - "$FLYDSL053_VERSION" "$MEGATP_AITER_SRC" <<'PY' 2>&1 | grep -v '^\[aiter\]' || fail=1
import pathlib, sys
import flydsl
assert flydsl.__version__ == sys.argv[1], flydsl.__version__
assert pathlib.Path(flydsl.__file__).resolve().is_relative_to("/opt/flydsl053"), flydsl.__file__
print("  flydsl", flydsl.__version__, "from", flydsl.__file__)
assert (pathlib.Path(sys.argv[2]) / "aiter/ops/flydsl/mega_moe_tp_gfx942.py").is_file(), "M25 kernels missing"
if pathlib.Path("/opt/sglang/python/sglang/srt/layers/moe/mega_moe_gfx942.py").is_file():
    from sglang.srt.layers.moe import mega_moe_gfx942 as m
    print("  MegaMoE TP kernels:", m.load_tp().__name__)
else:
    print("  --   base SGLang has no MegaMoE TP integration; follow Flash guide section 10 before CP launch")
PY
else
  echo "  --   skipped (WITH_MEGATP=0); evaluation-megatp has its own verify_aiter_megatp.sh"
fi

echo "== launcher dry run"
SGLANG_LAUNCHER_DRY_RUN=1 bash "$HERE/../launch_server_flash.sh" >/dev/null \
  && ok "launch_server_flash.sh resolves" || bad "launch_server_flash.sh dry run"
SGLANG_LAUNCHER_DRY_RUN=1 bash "$HERE/../launch_server_pro.sh" >/dev/null \
  && ok "launch_server_pro.sh resolves" || bad "launch_server_pro.sh dry run"
SGLANG_LAUNCHER_DRY_RUN=1 MEGATP_AITER_SRC="$MEGATP_AITER_SRC" \
  bash /opt/scripts/server_dsv41flash_tp4_cp_megamoe.sh >/dev/null \
  && ok "server_dsv41flash_tp4_cp_megamoe.sh resolves" || bad "server_dsv41flash_tp4_cp_megamoe.sh dry run"

[[ $fail == 0 ]] && echo "ALL CHECKS PASSED" || { echo "SOME CHECKS FAILED"; exit 1; }
