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
| [launch_pro_megamoe.sh](launch_pro_megamoe.sh) | DeepSeek-V4-Pro-0813 on 8 GPUs (TP8) with the MegaMoE TP kernels, DSpark on |
| [megamoe-pro-1223.md](megamoe-pro-1223.md) | Validation: Pro with MegaMoE TP vs the A16WMIX MoE, correctness and performance |

## What changes

| | Old (`evaluation/`) | New (this directory) |
| --- | --- | --- |
| AITER | AFDEAPAC/aiter `2f8175a13` + `aiter-0001` patch, in `/opt/aiter` | [bozha1115/aiter `dsv41-flash-gfx942-megatp`](https://github.com/bozha1115/aiter/tree/dsv41-flash-gfx942-megatp) `558343fcf1`, in `/opt/aiter-megatp` |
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

`558343fcf1` merges the four commits after `bbcff111` (luocheng25/aiter `luocheng/mega-tp-w2h-v3` `60d8b8bd`), again
only in the MegaMoE TP files. Three are MI308X (80 CU) support, selected by CU count, so the MI300X / MI325X kernels
are unchanged; `60d8b8bd` computes the ag_rs y kernel's landing offset at run time, so a batch size the warmup did not
see no longer compiles a kernel on its first call. On MI325X (`launch_flash_megamoe.sh ROLE=prefill`, against
`2020cbf729`): greedy outputs at concurrency 1 differ only where two runs of `2020cbf729` also differ (past 512 tokens
of context), correctness 17.98 / 19.21 per 1K against 18.16 / 19.39 with severe 0, 32K and pure-prefill throughput
within noise (64K cache 0.85, concurrency 4/8/16/32: 523 / 565 / 571 / 578K against 521 / 556 / 570 / 577K input
tok/s).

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

## GSM8K accuracy (Flash full validation)

Full validation includes the guide's decode-vs-prefill correctness check, needle test, and GSM8K accuracy.
Run the full **1,319-question** GSM8K test set separately for `ROLE=prefill` (CP4 + head-split decode) and
`ROLE=decode` (plain TP4). Both roles serve generation. Use a normal serving instance, not a fake-prefill benchmark
server, and finish accuracy checks before starting the performance matrix.

### Evaluator setup

Use `sgl-eval` from a separate client virtualenv, not `/opt/venv-megatp` or the server's Python environment.
This checkout's [`python/pyproject.toml`](../python/pyproject.toml) test extra pins version `0.1.2`:

```bash
python3 -m venv /opt/venv-sgl-eval
/opt/venv-sgl-eval/bin/python -m pip install 'sgl-eval==0.1.2'
```

### Run independently of VS Code

Run the commands below from the repository root, in the same shell. Check that GPUs 4–7, HTTP port 30011 and
distributed-init port 33234 are free first. The example uses the launcher's defaults for `ROLE=decode`; repeat
with `ROLE=prefill` in a new run directory for CP4. `setsid nohup`, redirected stdin and file-backed logs keep
both processes running across terminal disconnects and VS Code restarts.

```bash
RUN="$PWD/results/gsm8k_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
# Change ROLE to prefill for the CP4 deployment; keep the other launch defaults.
setsid nohup env ROLE=decode DEVS=4,5,6,7 NUMA=1 PORT=30011 \
  bash evaluation-megatp/launch_flash_megamoe.sh \
  --dist-init-addr 127.0.0.1:33234 \
  > "$RUN/server.log" 2>&1 < /dev/null &
echo $! > "$RUN/server.pid"
printf 'Run directory: %s\n' "$RUN"
```

Wait until `curl --fail http://127.0.0.1:30011/health` succeeds and check `server.log` for startup errors. Then run:

```bash
setsid nohup /opt/venv-sgl-eval/bin/sgl-eval run gsm8k \
  --base-url http://127.0.0.1:30011/v1 \
  --num-examples 1319 --temperature 0 --top-p 1 --max-tokens 8192 --no-thinking \
  --out-dir "$RUN/eval" \
  > "$RUN/gsm8k.log" 2>&1 < /dev/null &
echo $! > "$RUN/eval.pid"
```

This fixes a **non-thinking, greedy regression configuration**, not the model's best-accuracy settings.
`sgl-eval` uses chat requests and its own GSM8K prompt and scorer; no legacy five-shot completion prompt is added.
If the model's chat template uses a thinking key other than `thinking`, set that key explicitly with
`--chat-template-kwarg`. For model-quality evaluation, use the model's recommended generation settings (or a
supported `--load-preset-from-model-id` preset) and establish a separate reference.

### Results and comparison

After reconnecting, restore `RUN` to the absolute directory printed above. Inspect `$RUN/gsm8k.log` and the
artifacts under `$RUN/eval/sgl_eval_*`; a finished background PID alone does not establish success.

For each baseline and candidate, record:

- accuracy, evaluated question count, request failures and truncation/finish statistics;
- evaluator version and effective generation settings;
- deployment role, SGLang/AITER commits and any local changes.

Compare only runs with the same harness, settings and deployment role. Investigate failures or truncation before
accepting an accuracy result. Stop the server when no longer needed; these commands do not stop it automatically.

**Reference status:** no MegaMoE TP GSM8K reference has been measured with this `sgl-eval` configuration yet.
The historical **90.45%** result (2026-12-24, 1,319 questions) used a custom five-shot `/generate` evaluator,
temperature 0, max 512 tokens and concurrency 64, on **old AITER, TP4 + attention-DP4** (SGLang `3a2925feeb`,
AITER `2f8175a13`, both with local changes). It is not a MegaMoE TP result and is not a comparable reference for
the chat evaluation above.

## MegaMoE TP for DeepSeek-V4-Pro

`launch_pro_megamoe.sh` serves DeepSeek-V4-Pro-0813 on all 8 GPUs (TP8 / EP1) with the MoE on MegaMoE TP: every GPU
holds all 384 routed experts at I/8 and 1/8 of the shared expert. The other settings are those of
`evaluation/launch_server_pro.sh`, including DSpark. Like `launch_flash_megamoe.sh` it needs SGLang from this checkout
(Pro support in `mega_moe_gfx942.py`: 128 × 128 shared-expert scales and hash-routed layers).

```bash
bash evaluation-megatp/launch_pro_megamoe.sh                       # port 30000, DSpark on
DSPARK=0 PORT=30010 bash evaluation-megatp/launch_pro_megamoe.sh   # DSpark off
SGLANG_LAUNCHER_DRY_RUN=1 bash evaluation-megatp/launch_pro_megamoe.sh
```

Accuracy checks and benchmarks of the [Pro guide](../evaluation/dsv4-pro-0813-evaluation-guide.md) (§4–6) run against
it unchanged (`SERVED=deepseek-v4-pro`). Results are in [megamoe-pro-1223.md](megamoe-pro-1223.md): correctness as
the Pro guide's reference, and against the A16WMIX MoE on this AITER TTFT −17% and TPOT −6% to −15% on 32K input /
1K output.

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

DeepSeek-V4-Pro-0813 and DSpark on this AITER (2026-12-23):

| Deployment | Result |
| --- | --- |
| Pro TP8, MegaMoE TP (`launch_pro_megamoe.sh`) | mismatch 19.5–20.4 per 1K with DSpark, 18.3 without, severe 0, needle 9/9; see [megamoe-pro-1223.md](megamoe-pro-1223.md) |
| Pro TP8, A16WMIX (`evaluation/launch_server_pro.sh` with its `PYTHONPATH` pointed at this AITER and SGLang, test only) | severe 0, needle 9/9, but mismatch 22.0–22.6 with DSpark and 21.2 without, about 3 per 1K above the old AITER with the same SGLang; use the MegaMoE launcher |
| Flash TP8 with DSpark (`DSPARK=1 launch_megatp.sh`) | mismatch 19.9 per 1K, severe 1 (fluent), needle 9/9, accept length as the guide |

The old `evaluation/` setup stays the reference for the numbers measured there.
