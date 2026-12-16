# DeepSeek-V4-Pro-0813 performance evaluation on MI325X

## Test conditions

- Hardware: 8 × AMD Instinct MI325X, gfx942, 304 CUs and 256 GiB per GPU; 2 × AMD EPYC 9655 (96 cores); host kernel Linux 6.8.0-147-generic.
- Target model: [`deepseek-ai/DeepSeek-V4-Pro-0813`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813), `DeepseekV4ForCausalLM`, 61 layers, hidden 7168, 384 routed experts (top 6, intermediate 3072); routed experts MXFP4, other weights FP8 with 128 × 128 block scales; DSpark draft layer (`mtp.0.*`, block size 5) bundled in the checkpoint.
- Source: SGLang [`6da5f6419628f49c0cd3eda3500764f609eacc5f`](https://github.com/bozha1115/sglang/tree/6da5f6419628f49c0cd3eda3500764f609eacc5f) (branch `dsv41-flash-gfx942`) and AITER [`2f8175a13ef88efb1d29ac46864d2cc0c944cbe0`](https://github.com/AFDEAPAC/aiter/tree/2f8175a13ef88efb1d29ac46864d2cc0c944cbe0) + `setup/patches/aiter-0001-*.patch` (Pro A16WMIX dispatch gate and tile rows). No SGLang patch: both Pro changes are commits on the branch.
- Runtime: Python 3.10, ROCm 10.0.0 (`rocm-sdk` wheels), PyTorch `2.12.0+rocm10.0.0`, Triton `3.8.0+git4cff872c.rocm10.0.0`, FlyDSL `0.4.0`, transformers `5.12.1`, SGLang kernel `0.4.6.post1`. SGLang and AITER were loaded from source through `PYTHONPATH`, as the launcher does.
- Environment: these numbers were measured in an earlier container that has the same ROCm, PyTorch, Triton and FlyDSL versions as the one built by [setup/setup_env.sh](setup/setup_env.sh) ([evaluation guide](dsv4-pro-0813-evaluation-guide.md) §1–2), but an older SGLang kernel build (`0.4.6.post1` instead of `0.4.10`). The same code produced the same results as an earlier run on SGLang `3a2925fee` with the same two Pro changes applied as a patch (8 shared cases: output tok/s within ±1.4%).
- Measurement date: 2026-12-16.

## Accuracy verification

Greedy re-check: 48 prompts (12 each of code, math, English QA and Chinese QA), temperature 0, up to 512 output tokens each, concurrency 8. Each output is re-scored with one prefill pass of prompt + output. A *mismatch* is an output token that is not the top-1 token of that pass; a *severe* token has probability < 1% under that pass.

Needle: a 6-digit code is placed at depth 10 / 50 / 90% of a 32K / 64K / 128K wikitext context; the model must return it.

Pass criteria (same as DeepSeek-V4.1-Flash): severe ≤ 2 per run with every severe token fluent in context, mismatch about 17–21 per 1k tokens, needle 9 / 9.

| Server | Runs | Output tokens | Mismatch / 1k tokens (mean, range) | Severe (total; per run) | Needle |
| --- | ---: | ---: | --- | --- | ---: |
| default (DSpark on) | 5 | 86497 | 19.38 (17.69–20.37) | 2; 0–2 | **9 / 9** |
| `DSPARK=0` | 1 | 16980 | 18.79 | 0 | — |
| Reference: FP4 → FP8 dequant, aiter FP8 MoE without swiglu clamp (known bug) | 1 | 17358 | 31.69 | 17 | — |

The two severe tokens are in one run and both are fluent: `从数组中选出` where the re-score pass prefers `数组` (0.055%), and `你好！这里提供两个版本` where it prefers `我` (0.031%). The known-bug configuration produces 17–21 per run (this run and two earlier ones), mostly fragments unrelated to the context (`yms`, `aku`, `otron`).

Run-to-run determinism: the same 6 prompt + output sequences, each re-scored 5 times, give a different top-1 token at 83 of 12288 positions. The A16WMIX MoE sums its second GEMM with BF16 atomic adds, whose order varies between runs; the same configuration on the earlier code gave 69–71. FP4 → FP8 dequant with `--moe-runner-backend triton` is fully deterministic (0 of 12288), measured with the dense GEMM on aiter Triton, where decode is 1.5–2.7× slower (see [Configuration choice](#configuration-choice)).

## Performance benchmark on MI325X

- Serving: TP8 / EP1, MXFP4 experts on the aiter gfx942 A16WMIX MoE (FP8 activations, `--moe-runner-backend aiter`), dense 128 × 128 block-FP8 GEMMs on CK, DSpark speculative decoding (block size 5 from the checkpoint, draft MoE on Triton), FP8 E4M3 KV cache, page size **256**, static memory fraction **0.90**, chunked prefill **8192** with mixed chunk, max running requests **32**, CUDA graph for decode only (batch ≤ 32), radix cache on. Launcher: [launch_server_pro.sh](launch_server_pro.sh) with default settings.
- Client: `sglang.bench_serving --backend sglang --dataset-name custom --request-rate inf`.
- Workload: `Salesforce/wikitext` `wikitext-103-raw-v1` text, seed **0**, tokenized corpus md5 `e7febad79977a341ba3179fd3673bc53` (the Pro and Flash tokenizers give the same corpus). All requests in a case share a prefix of length input × target cache, followed by a unique suffix; total input length is exact. The model continues the text freely.
- Cache control: `/flush_cache` before each case; for cache > 0, one request with the same prefix fills the cache first. One excluded warmup round per input length. Actual cache is the server-reported cached prompt tokens; prefixes are aligned to 256-token pages, so actual cache is 0.1–0.8 percentage points below target.
- Output tok/s and Total tok/s are aggregate for all eight GPUs. Total tok/s includes prompt tokens, including cached tokens, plus output tokens. TTFT is in seconds; TPOT is in milliseconds. Accept length is the mean number of tokens accepted per DSpark verification step, including the token produced by the verification step.

### Mixed serving: prefix-cache matrix

Concurrency **8**, **64 measured requests** per case.

#### 32K input

| ISL/OSL | Target cache | Actual cache | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Accept length | Success |
|---|---|---|---|---|---|---|---|---|---|
| 32K/512 | 0% | 0.00% | 7.02 | 51.69 | 64.84 | 126.69 | 8235.08 | 2.45 | 64/64 |
| 32K/512 | 30% | 29.61% | 4.76 | 40.61 | 52.16 | 165.40 | 10750.72 | 2.46 | 64/64 |
| 32K/512 | 60% | 59.23% | 3.34 | 29.72 | 38.21 | 228.31 | 14840.40 | 2.36 | 64/64 |
| 32K/512 | 90% | 89.38% | 2.10 | 17.24 | 21.48 | 418.47 | 27200.53 | 2.36 | 64/64 |
| 32K/1K | 0% | 0.00% | 6.88 | 31.97 | 42.73 | 211.39 | 6975.83 | 2.62 | 64/64 |
| 32K/1K | 30% | 29.61% | 4.75 | 26.13 | 32.85 | 264.28 | 8721.26 | 2.60 | 64/64 |
| 32K/1K | 60% | 59.23% | 3.15 | 19.97 | 25.96 | 348.50 | 11500.57 | 2.68 | 64/64 |
| 32K/1K | 90% | 89.38% | 2.10 | 14.34 | 17.72 | 518.98 | 17126.23 | 2.54 | 64/64 |
| 32K/2K | 0% | 0.00% | 6.89 | 20.73 | 27.16 | 333.16 | 5663.74 | 2.95 | 64/64 |
| 32K/2K | 30% | 29.61% | 4.75 | 17.34 | 21.70 | 406.66 | 6913.18 | 3.07 | 64/64 |
| 32K/2K | 60% | 59.23% | 3.13 | 14.39 | 18.15 | 502.71 | 8546.05 | 3.07 | 64/64 |
| 32K/2K | 90% | 89.38% | 2.10 | 11.53 | 15.58 | 643.21 | 10934.56 | 2.99 | 64/64 |

#### 64K input

| ISL/OSL | Target cache | Actual cache | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Accept length | Success |
|---|---|---|---|---|---|---|---|---|---|
| 64K/512 | 0% | 0.00% | 18.91 | 92.32 | 126.89 | 69.76 | 8999.15 | 2.41 | 64/64 |
| 64K/512 | 30% | 29.61% | 14.52 | 70.54 | 88.10 | 92.72 | 11961.03 | 2.43 | 64/64 |
| 64K/512 | 60% | 59.61% | 7.61 | 46.07 | 65.22 | 143.81 | 18551.99 | 2.51 | 64/64 |
| 64K/512 | 90% | 89.77% | 2.38 | 22.19 | 27.37 | 317.67 | 40978.91 | 2.36 | 64/64 |
| 64K/1K | 0% | 0.00% | 13.49 | 52.84 | 71.20 | 126.66 | 8232.74 | 2.68 | 64/64 |
| 64K/1K | 30% | 29.61% | 9.73 | 41.39 | 54.71 | 163.69 | 10639.76 | 2.63 | 64/64 |
| 64K/1K | 60% | 59.61% | 6.40 | 28.77 | 38.70 | 237.31 | 15425.35 | 2.69 | 64/64 |
| 64K/1K | 90% | 89.77% | 2.37 | 17.13 | 22.19 | 415.71 | 27021.07 | 2.50 | 64/64 |
| 64K/2K | 0% | 0.00% | 13.50 | 31.42 | 43.96 | 218.02 | 7194.51 | 2.99 | 64/64 |
| 64K/2K | 30% | 29.61% | 8.46 | 25.32 | 34.55 | 271.33 | 8954.00 | 3.05 | 64/64 |
| 64K/2K | 60% | 59.61% | 6.30 | 19.10 | 24.11 | 370.93 | 12240.80 | 3.06 | 64/64 |
| 64K/2K | 90% | 89.77% | 2.39 | 13.21 | 17.68 | 552.33 | 18227.04 | 2.92 | 64/64 |

#### 128K input

| ISL/OSL | Target cache | Actual cache | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Accept length | Success |
|---|---|---|---|---|---|---|---|---|---|
| 128K/512 | 0% | 0.00% | 35.85 | 180.59 | 227.67 | 35.29 | 9070.74 | 2.38 | 64/64 |
| 128K/512 | 30% | 29.81% | 30.02 | 134.66 | 186.38 | 47.42 | 12186.87 | 2.53 | 64/64 |
| 128K/512 | 60% | 59.90% | 15.55 | 86.41 | 100.79 | 75.58 | 19425.24 | 2.34 | 64/64 |
| 128K/512 | 90% | 89.81% | 3.75 | 32.87 | 39.93 | 205.73 | 52873.47 | 2.42 | 64/64 |
| 128K/1K | 0% | 0.00% | 37.52 | 98.50 | 125.84 | 66.27 | 8548.58 | 2.58 | 64/64 |
| 128K/1K | 30% | 29.81% | 24.34 | 74.38 | 97.80 | 88.46 | 11411.51 | 2.65 | 64/64 |
| 128K/1K | 60% | 59.90% | 12.61 | 49.90 | 62.86 | 134.82 | 17391.67 | 2.52 | 64/64 |
| 128K/1K | 90% | 89.81% | 3.73 | 22.32 | 29.12 | 314.38 | 40555.29 | 2.61 | 64/64 |
| 128K/2K | 0% | 0.00% | 33.39 | 53.98 | 72.49 | 122.76 | 7979.12 | 3.04 | 64/64 |
| 128K/2K | 30% | 29.81% | 20.89 | 42.23 | 56.33 | 158.82 | 10323.48 | 3.00 | 64/64 |
| 128K/2K | 60% | 59.90% | 12.56 | 30.04 | 39.16 | 229.26 | 14902.10 | 2.83 | 64/64 |
| 128K/2K | 90% | 89.81% | 3.70 | 15.80 | 21.23 | 456.51 | 29673.24 | 3.04 | 64/64 |

Notes:

- Prefill dominates at low cache. With mixed chunk, the prefill chunks of new requests run in the same batches as the decode of running requests, so TPOT includes prefill time: at 128K / 512 / cache 0%, TPOT mean is 180.59 ms against 32.87 ms at cache 90%.
- At cache 0%, TTFT P90 at output 512 is higher than at 1K / 2K (64K: 18.91 s vs 13.49 s). With short outputs, requests finish sooner and more of the 8 concurrent requests are in prefill at the same time.
- Accept length is 2.34–3.07 and grows with output length. It depends on the generated text, so repeated runs of a case can differ by several percent in accept length and TPOT.

### Configuration choice

Same 8 cases (32K / 64K / 128K input, output 1K, cache 0 / 90%, plus 32K with output 512 / 2K at cache 0%), DSpark on, measured on the earlier code (SGLang `3a2925fee` with the same two Pro changes applied as a patch):

| MoE / dense GEMM | TPOT mean vs Triton MoE | Output tok/s vs Triton MoE | Severe (1 run) |
| --- | --- | --- | --- |
| FP4 → FP8 dequant, `--moe-runner-backend triton`, dense GEMM on aiter Triton | baseline | baseline | 0 |
| A16WMIX MoE, dense GEMM on aiter Triton | −6% to −12% | +5% to +14% | 0 |
| A16WMIX MoE, dense GEMM on CK (default) | −32% to −63% | +41% to +168% | 0 |

The dense GEMM switch matters most: aiter's Triton block-FP8 GEMM has no tuned config for Pro's decode shapes (K = 7168: fused `wq_a` + `wkv`, shared expert `w13`) and was about half of the decode GPU time.

## Reproduction

Use the [evaluation guide](dsv4-pro-0813-evaluation-guide.md) for environment setup. From this folder, start a fresh server (guide §3), then:

```bash
MODEL=/models/DeepSeek-V4-Pro-0813
TOKENIZER_MODEL=$MODEL python3 -I correctness_check.py pro_check
python3 -I needle_check.py pro_needle $MODEL .corpus_ids_DeepSeek-V4-Pro-0813.json
MODEL=$MODEL SERVED=deepseek-v4-pro DATA=data_pro MODEL_TITLE="DeepSeek-V4-Pro-0813" \
  ./run_matrix.sh 64 results/pro_matrix.jsonl
```
