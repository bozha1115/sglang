# DeepSeek-V4.1-Flash with MegaMoE TP on MI325X (2026-12-21)

Validation behind [launch_flash_megamoe.sh](launch_flash_megamoe.sh): the w2h-v3 MegaMoE TP kernels against the
earlier M25 ones, on the two 4-GPU instance types of a prefill / decode split.

## Setup

| | |
| --- | --- |
| Hardware | 8 × MI325X; every run on one 4-GPU instance (GPUs 0–3, NUMA 0) |
| Model | `/models/DeepSeek-V4.1-Flash` |
| SGLang | `dsv41-flash-gfx942` with the MegaMoE integration and the two attention-TP padding fixes (the commits before this one) |
| AITER | bozha1115/aiter `dsv41-flash-gfx942-megatp` `2020cbf7` = `a8386c5f` + luocheng25/aiter `luocheng/mega-tp-w2h-v3` `bbcff111` |
| Kernels compared | **w2h-v3** (`bbcff111`) vs **M25** (`30f5a30c5`, the MegaMoE code of `a8386c5f`); only `SGLANG_MEGA_TP_AITER_SRC` differs |
| FlyDSL | 0.5.3 (`/opt/venv-megatp`) |

Instances (settings as in `launch_flash_megamoe.sh`):

| `ROLE` | Attention | MegaMoE mode | MEMFRAC |
| --- | --- | --- | --- |
| `prefill` | prefill CP4 (interleave), decode split by head (`--enable-cp-decode-attn-tp`) | prefill `ag_rs`, decode `ar` | 0.89 |
| `decode` | plain TP4 | `ag_rs` (the MoE row transport gives each GPU 1/4 of the rows) | 0.80 |

Both run with `--enable-decoder-swa-bounded-replay`, decode-only CUDA graph, chunked prefill 16384, max running 136.

Probes:
- correctness: 48 prompts, greedy, decode tokens re-scored by prefill; mismatch per 1K tokens and severe tokens
  (decode token with prefill probability < 1%) — `correctness_check.py` of the evaluation guide;
- needle: 9 cases up to 32K context;
- performance: warm decode (32K input already in the prefix cache, 1K output, 16 requests) at concurrency 4 / 8, TPOT
  mean; prefill 32K input, output 1, cache 0, 32 requests at concurrency 4 / 8, input tok/s;
- order M25, w2h-v3, w2h-v3, M25 (or w2h-v3, M25) to cancel drift.

## Results

| Instance | Metric | M25 | w2h-v3 | w2h-v3 / M25 |
| --- | --- | --- | --- | --- |
| `prefill` | decode TPOT c4 | 7.377 ms | 7.454 ms | 1.010 |
| | decode TPOT c8 | 8.890 ms | 8.909 ms | 1.002 |
| | prefill 32K c4 | 73.7K tok/s | 73.9K tok/s | 1.003 |
| | prefill 32K c8 | 73.8K tok/s | 74.2K tok/s | 1.005 |
| | KV pool | 43.4M tokens | 46.1M tokens | +6.2% |
| | correctness (mismatch/1K, severe) | 18.2–19.0, 0 | 18.0–18.3, 0 | |
| `decode` | decode TPOT c4 | 7.895 ms | 7.860 ms | 0.996 |
| | decode TPOT c8 | 9.497 ms | 9.265 ms | 0.976 |
| | KV pool | 35.4M tokens | 38.1M tokens | +7.5% |
| | correctness (mismatch/1K, severe) | 18.1–19.7, 0 in 6 rounds | 17.0–18.9, 1 in 6 rounds | |

- Needle 9/9 on every server.
- The w2h-v3 decode TPOT at c4 on the `prefill` instance is the "graph M4 0.951×" slow point listed in the kernels'
  own README (section 6); it is reproducible (7.453 / 7.454 / 7.445 ms over three runs).
- The one severe token (w2h-v3, `decode` instance) is a fluent near-tie: decode chose 孤独 where prefill re-scoring
  gives 游 0.994; the other five rounds had none. The same class appeared at a similar rate on earlier A16WMIX and
  M25 runs.
- Same per-block spread across runs: TPOT within 0.1%, prefill within 0.8%.

### Final tree

The ported branch (these commits on top of `dc210302a3`) with AITER `2020cbf7` as both the main and the MegaMoE
tree:

| Instance | Correctness (mismatch/1K, severe) | Needle | Decode TPOT c4 / c8 | Prefill 32K c4 / c8 |
| --- | --- | --- | --- | --- |
| `prefill` | 18.70, 0 | 9/9 | 7.453 / 8.910 ms | 73.8K / 73.9K tok/s |
| `decode` | 18.81, 0 | 9/9 | 7.858 / 9.278 ms | — |

## Determinism

`prefill` instance, 48 prompts, greedy, 128 tokens, three runs with the cache flushed before each, every token
logprob compared bitwise:

| Concurrency | Bitwise identical pairs |
| --- | --- |
| 1 (decode CUDA graph on / off) | 96 / 96 |
| 8 | 66 / 96 (71 / 96 token-identical) |

At concurrency 1 the server is fully reproducible: MegaMoE has no run-to-run noise (the A16WMIX MoE's BF16 atomic
add, the only such source found on 12-12, is gone). At concurrency 8, 24 of the 30 differing pairs differ at the
first token: a request's result depends on which requests it is batched with (batch-size-dependent tiers, tiles,
split-K and CP sharding), not on randomness.

## Issues found and fixed on the way

| Symptom on the `decode` instance | Cause | Fix |
| --- | --- | --- |
| `HSA_STATUS_ERROR_EXCEPTION` on the first warmup request, M25 and w2h-v3 alike | extend padded to a multiple of attn_tp_size, `token_req_indices` sized to the padded count from the real lengths (uninitialized rows) | commit "token_req_indices for extends padded to attn_tp_size" |
| `size of tensor a (8) must match the size of tensor b (6)` with bounded replay | the bounded-replay tail mixed padded and real row counts | commit "bounded-replay tail for extends padded to attn_tp_size" |
| out of GPU memory on the second 32K needle prompt | MEMFRAC 0.89 leaves too little for attention over a whole 16K chunk per GPU | `ROLE=decode` uses MEMFRAC 0.80 |

## Not validated

- PD disaggregation between a `ROLE=prefill` and a `ROLE=decode` service: KV transfer from the CP instance to the
  plain TP4 instance, and both services in `--disaggregation-mode`.
- Two instances behind a router (the 44-case 2 × 4 matrix was run on 12-18 with M25 only).
- DSpark / MTP, DeepSeek-V4-Pro.
