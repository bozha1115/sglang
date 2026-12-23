# DeepSeek-V4-Pro-0813 with MegaMoE TP on MI325X (2026-12-23)

Validation behind [launch_pro_megamoe.sh](launch_pro_megamoe.sh): DeepSeek-V4-Pro-0813 on 8 GPUs with the MoE on the
MegaMoE TP kernels of the mega-tp AITER, against the A16WMIX MoE of
[`../evaluation/launch_server_pro.sh`](../evaluation/launch_server_pro.sh) on the same AITER.

## Setup

| | |
| --- | --- |
| Hardware | 8 × MI325X, one TP8 server on all 8 GPUs |
| Model | `/models/DeepSeek-V4-Pro-0813` (routed experts MXFP4, other weights FP8 with 128 × 128 block scales, 3 hash-routed MoE layers, DSpark draft layer in the checkpoint) |
| SGLang | `dsv41-flash-gfx942` with commit "DSv4-Pro gfx942: MegaMoE TP for the Pro checkpoint" |
| AITER | bozha1115/aiter `dsv41-flash-gfx942-megatp` `2020cbf7` in `/opt/aiter-megatp`, FlyDSL 0.5.3 (`/opt/venv-megatp`) |

Server (`launch_pro_megamoe.sh` defaults): TP8 / EP1, MegaMoE TP "DeepSeek-V4-Pro TP8" (every GPU all 384 routed
experts at I/8 and 1/8 of the shared expert; `ar` for decode, `ag_rs` for larger batches), dense block-FP8 GEMMs on
CK, FP8 KV cache, static memory fraction 0.90, chunked prefill 8192 with mixed chunk, max running requests 32, decode
CUDA graph (batch ≤ 32), radix cache on, DSpark on (block size 5, draft MoE on Triton). Apart from the MoE these are
the settings of `evaluation/launch_server_pro.sh`. Startup takes 160–200 s with the weights in the page cache.

Probes:
- correctness: 48 prompts, greedy, up to 512 tokens, concurrency 8; decode tokens re-scored by prefill; mismatch per
  1K tokens and severe tokens (probability < 1% under the re-score), `correctness_check.py` of the evaluation guide.
  Pass: severe ≤ 2 per run, all fluent; mismatch about 17–21;
- needle: 32K / 64K / 128K × depth 10 / 50 / 90%;
- performance: `run_matrix.sh` cases 32K input / 1K output at cache 0% and 90%, concurrency 8, 64 requests, as the
  [Pro performance report](../evaluation/dsv4-pro-0813-mi325x-performance-1216.md).

## Results

### Correctness

| MoE (AITER) | DSpark | Mismatch / 1K | Severe | Needle |
| --- | --- | --- | --- | --- |
| **MegaMoE TP (new)**, `launch_pro_megamoe.sh` | on | 20.37, 19.48 | 0, 0 | 9 / 9 |
| | off | 18.30 | 0 | — |
| MegaMoE TP (new), same code, earlier runs | on | 21.16, 20.23, 19.46 | 0 | 9 / 9 |
| | off | 18.71, 18.42 | 0 | 9 / 9 |
| A16WMIX (new), `evaluation/launch_server_pro.sh` | on | 22.60, 22.02 | 0, 0 | 9 / 9 |
| | off | 21.21 | 0 | — |
| A16WMIX (old `/opt/aiter`), same SGLang | on | 19.65, 18.62 | 0, 0 | — |
| Pro guide reference (A16WMIX, old AITER) | on | 17.69–20.37 (5 runs) | 0–2 | 9 / 9 |
| | off | 18.79 | 0 | — |

MegaMoE passes and matches the old-AITER reference. On the new AITER the A16WMIX MoE is about 3 per 1K higher than
on the old one, with DSpark on and off and with the same SGLang, while MegaMoE on the same AITER is not; the shift is
in the new AITER's Pro A16WMIX path, not in the dense layers. Severe tokens stay at 0, so it is a small numerical
change, not the known MoE error (FP8 dequant without the swiglu clamp: about 32 per 1K and 17–21 non-fluent severe
tokens per run). It is not investigated further: Pro is meant to run on MegaMoE.

### Performance

Both on the new AITER and the same SGLang, DSpark on, one run each:

| Case | Metric | A16WMIX | MegaMoE TP | Change |
| --- | --- | --- | --- | --- |
| 32K / 1K, cache 0% | TTFT P90 | 7.24 s | 6.02 s | −17% |
| | TPOT mean / P90 | 33.21 / 42.47 ms | 28.18 / 35.56 ms | −15% / −16% |
| | Output tok/s | 204.2 | 242.1 | +19% |
| | Total tok/s | 6739 | 7990 | +19% |
| | Accept length | 2.61 | 2.62 | |
| 32K / 1K, cache 90% (actual 89.38%) | TTFT P90 | 2.20 s | 1.82 s | −17% |
| | TPOT mean / P90 | 14.24 / 18.58 ms | 13.42 / 16.76 ms | −6% / −10% |
| | Output tok/s | 513.0 | 551.8 | +8% |
| | Total tok/s | 16927 | 18209 | +8% |
| | Accept length | 2.58 | 2.50 | |

- An earlier MegaMoE run of the same code gave TTFT P90 5.87 / 1.81 s, TPOT 28.33 / 13.35 ms, output 242.1 / 553.9
  tok/s: within 2.6% of the table.
- The Pro performance report (A16WMIX, old AITER, older container) has 6.88 s / 31.97 ms / 211.39 tok/s and
  2.10 s / 14.34 ms / 518.98 tok/s for the same two cases.
- The gain is largest where prefill dominates (cache 0%); at cache 90% most of the time is decode, where each GPU
  routes only a few rows per step.

## Issues found and fixed on the way

The MegaMoE TP adapter in SGLang only handled the Flash checkpoint. Both fixed in the commit above; Flash is
unchanged (block 32, no hash layers): with the commit, `launch_flash_megamoe.sh` `ROLE=prefill` mismatch 18.14,
severe 0, needle 9/9 and `ROLE=decode` 17.66, severe 0 (earlier 18.2–19.0 and 17.0–18.9).

| Symptom | Cause | Fix |
| --- | --- | --- |
| `shared_w1_scale: E8M0 scales of a [768, 7168] weight are [24, 224] (32x32 blocks) or [6, 56] (128x128 blocks), got [12, 56]` at load | the shared expert was cut per rank for 32 × 32 scale blocks (Flash); Pro's are 128 × 128 | block size taken from the checkpoint's scale shape |
| `HashTopK.forward() missing 1 required positional argument: 'input_ids'` at the first forward | Pro's first 3 MoE layers route by token id; the gfx942 MegaMoE path dropped the ids | token ids passed to the top-k, sliced like each rank's rows |

## Not validated

- Other cases of the 36-case matrix (64K / 128K input, 512 / 2K output, cache 30% / 60%) and higher concurrency.
- Run-to-run determinism (MegaMoE was bitwise reproducible at concurrency 1 on Flash).
- PD disaggregation and multi-node.
- DSpark draft MoE on MegaMoE: the draft layer stays on Triton; aiter's MegaMoE table has no Pro draft shape.
