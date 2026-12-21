# DeepSeek-V4.1-Flash with the mega-tp AITER (MI325X)

This directory runs DeepSeek-V4.1-Flash on a newer AITER while the existing setup in
[`../evaluation/`](../evaluation/) stays untouched. That setup uses `/opt/aiter`
with FlyDSL 0.4.0. Its documents, launchers and reference results still describe the
old AITER and are not edited here.

| File | Content |
| --- | --- |
| [setup_aiter_megatp.sh](setup_aiter_megatp.sh) | Installs the mega-tp AITER in `/opt/aiter-megatp` and FlyDSL 0.5.3 in the venv `/opt/venv-megatp` |
| [verify_aiter_megatp.sh](verify_aiter_megatp.sh) | Checks commits, FlyDSL version, imports and GPUs. Also confirms the old environment is still there |
| [launch_megatp.sh](launch_megatp.sh) | Runs an existing launcher (default `evaluation/launch_server_flash.sh`) on the mega-tp AITER |
| [launch_flash_megamoe.sh](launch_flash_megamoe.sh) | One 4-GPU Flash instance with the MegaMoE TP kernels: `ROLE=prefill` (prefill CP4 + head-split decode) or `ROLE=decode` (plain TP4) |
| [aiter-megatp-vs-old-1219.md](aiter-megatp-vs-old-1219.md) | Validation: old vs new AITER, correctness and performance on 3 deployments |
| [megamoe-flash-1221.md](megamoe-flash-1221.md) | Validation: MegaMoE TP w2h-v3 vs M25 kernels on both instance types, determinism |

## What changes

| | Old (`evaluation/`) | New (this directory) |
| --- | --- | --- |
| AITER | AFDEAPAC/aiter `2f8175a13` + `aiter-0001` patch, in `/opt/aiter` | [bozha1115/aiter `dsv41-flash-gfx942-megatp`](https://github.com/bozha1115/aiter/tree/dsv41-flash-gfx942-megatp) `2020cbf729`, in `/opt/aiter-megatp` |
| FlyDSL | 0.4.0 (system site-packages) | 0.5.3, plus amd-mori 1.2.5 (venv `/opt/venv-megatp`, which also sees the system site-packages) |
| SGLang, launch args, env vars | `/opt/sglang`, `evaluation/` launchers | the same, unchanged |

The new AITER branch is luocheng25/aiter `luocheng/mega-tp-v41-tp4` @ `30f5a30c5`
(ROCm/aiter main `ab0223ec` plus the MegaMoE TP gfx942 kernels) with 5 commits on top:
1. the DSv4.1-Flash tuned GEMM configs and gfx942 kernels
2. the tuned A16WMIX MoE in its own `moe_2stage_a16wmix_dsv41` namespace
3. `rmsnorm_dual_ptq`
4. the gfx942 custom all-reduce cutoff and a JIT import fix
5. a Triton 3.8 compatibility guard

`2020cbf729` merges luocheng25/aiter `luocheng/mega-tp-w2h-v3` `bbcff111` on top of these (`a8386c5f13`): it
moves the MegaMoE TP kernels (`aiter/ops/flydsl/*mega_moe_tp_gfx942*`) from M25 to the w2h-v3 family and touches no
other file, so the A16WMIX / TP8 / attention-DP results of `aiter-megatp-vs-old-1219.md` stand.

All DSv4.1 tuning from the old AITER is carried over, including the DSv4-Pro A16WMIX
gate that used to be the `aiter-0001` patch. Shapes and call contracts outside the
DSv4.1 gate fall back to the base branch's generic kernels.

## Setup

Start from the container prepared by
[`evaluation/setup/setup_env.sh`](../evaluation/setup/setup_env.sh) (guide §1–2). Then:

```bash
bash evaluation-megatp/setup_aiter_megatp.sh 2>&1 | tee setup_aiter_megatp.log
bash evaluation-megatp/verify_aiter_megatp.sh          # ends with ALL OK
```

The new AITER has no prebuilt JIT modules. The first server start compiles them into
`/opt/aiter-megatp/aiter/jit`, which takes noticeably longer than a normal start. Later
starts reuse them.

## Launch

Prefix the guide's launch command with `launch_megatp.sh`. Every launcher variable
works as before:

```bash
# TP8, same configuration as guide §3
bash evaluation-megatp/launch_megatp.sh

# check the effective command and env without using the GPUs
SGLANG_LAUNCHER_DRY_RUN=1 bash evaluation-megatp/launch_megatp.sh

# another launcher, e.g. the TP4 one, plus extra sglang args
PORT=8040 bash evaluation-megatp/launch_megatp.sh \
  evaluation/setup/opt_scripts/server_dsv41flashptpc_tp4.sh --log-level info
```

`launch_megatp.sh` does not edit the launcher. While the launcher runs, its
`AITER_ROOT=/opt/aiter` line is replaced with `/opt/aiter-megatp`, and `PYTHON_BIN`
defaults to `/opt/venv-megatp/bin/python`. The dry-run output differs from the original
launcher's only in the Python path and `PYTHONPATH`.

Accuracy checks, benchmark data and benchmarks (guide §4–7) run against the server
unchanged.

## MegaMoE TP

`launch_flash_megamoe.sh` runs the MoE on the MegaMoE TP kernels of `/opt/aiter-megatp` (`--moe-a2a-backend
megamoe`, every GPU holds all 384 experts at I/4). It needs SGLang from this checkout (`dsv41-flash-gfx942` with
`python/sglang/srt/layers/moe/mega_moe_gfx942.py`); `/opt/sglang` does not have the integration. The launcher puts
this checkout's `python/` on `PYTHONPATH` (override with `SGLANG_ROOT`).

```bash
# prefill CP4 + head-split decode (serves prefill and decode), GPUs 0-3
ROLE=prefill DEVS=0,1,2,3 NUMA=0 PORT=30001 bash evaluation-megatp/launch_flash_megamoe.sh

# plain TP4 for a decode service, GPUs 4-7
ROLE=decode DEVS=4,5,6,7 NUMA=1 PORT=30002 bash evaluation-megatp/launch_flash_megamoe.sh \
  --dist-init-addr 127.0.0.1:32234

# command and environment only
SGLANG_LAUNCHER_DRY_RUN=1 ROLE=decode bash evaluation-megatp/launch_flash_megamoe.sh
```

Extra arguments go to `sglang.launch_server`. Results, including what is not validated yet (PD disaggregation
between the two roles, DSpark, Pro), are in [megamoe-flash-1221.md](megamoe-flash-1221.md).

## Rollback

Launch with the `evaluation/` launchers directly, as before. They use `/opt/aiter` and
the system Python with FlyDSL 0.4.0, and nothing in that path was modified. To remove the
new environment: `rm -rf /opt/aiter-megatp /opt/venv-megatp`.

## Validation summary

Details are in [aiter-megatp-vs-old-1219.md](aiter-megatp-vs-old-1219.md). Old and new
were run on the same machine with the same SGLang and settings:

| Deployment | Correctness (old → new) | Performance, geomean new / old |
| --- | --- | --- |
| 2 × (TP4 + prefill CP4 + MegaMoE TP) | PASS → PASS, 44/44 cells | TPOT 0.985, prefill tok/s 1.029 |
| 2 × (TP4 + attn-DP4), A16WMIX | PASS → PASS, 44/44 cells | TPOT 0.986, prefill tok/s 1.004 |
| TP8, A16WMIX (guide launcher) | same rare A16WMIX synonym tokens on both (3 vs 2 in 8 rounds) | decode TPOT −1.1~−1.6%, prefill flat |

DeepSeek-V4-Pro-0813 and DSpark have not been validated on this AITER yet. Keep using
`evaluation/` for those.
