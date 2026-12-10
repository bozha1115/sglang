# DeepSeek-V4.1-Flash performance evaluation on MI325X

## Test conditions

- Hardware: 8 × AMD Instinct MI325X, gfx942, 304 CUs and 256 GiB per GPU; 2 × AMD EPYC 9655 (96 cores); host kernel Linux 6.8.0-147-generic.
- Target model: [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), `DeepseekV41ForCausalLM`; routed experts MXFP4, other weights FP8 with 32 × 32 block scales.
- Source: SGLang [`3a2925feebe6314c15f49e52c7e4a6fe2de0c1eb`](https://github.com/AFDEAPAC/sglang/tree/3a2925feebe6314c15f49e52c7e4a6fe2de0c1eb) and AITER [`2f8175a13ef88efb1d29ac46864d2cc0c944cbe0`](https://github.com/AFDEAPAC/aiter/tree/2f8175a13ef88efb1d29ac46864d2cc0c944cbe0).
- Runtime: Ubuntu 22.04, Python 3.10, ROCm 10.0.0, PyTorch `2.12.0+rocm10.0.0`, Triton `3.8.0+rocm10.0.0.git4cff872`, FlyDSL `0.4.0`, SGLang kernel `0.4.6.post1`, transformers `5.12.1`.
- Measurement dates: 2026-12-04 (mixed-serving matrix), 2026-12-08 (high concurrency, pure prefill / decode), 2026-12-09 (DSpark).
- Environment note: these results were measured in a prebuilt image that is no longer available. The [evaluation guide](dsv4.1-flash-evaluation-guide.md) rebuilds the same SGLang / AITER commits and the same ROCm, PyTorch and Triton versions from `ubuntu:22.04`. In the rebuilt environment, ROCm comes from the `rocm-sdk` wheels, SGLang kernel is `0.4.10` built from the same SGLang tree, and torchvision is `0.27.0`. The patches in `setup/patches/` do not change the configurations measured here. The accuracy check was repeated in the rebuilt environment (below); performance has not yet been re-measured there.

## Accuracy verification

Greedy re-check: 48 prompts (12 each of code, math, English QA and Chinese QA), temperature 0, up to 512 output tokens each, concurrency 8. Each output is re-scored with one prefill pass of prompt + output. A *mismatch* is an output token that is not the top-1 token of that pass; a *severe* token has probability < 1% under that pass. Severe must be 0.

Needle: a 6-digit code is placed at depth 10 / 50 / 90% of a 32K / 64K / 128K wikitext context; the model must return it.

| Environment | Server | Output tokens | Mismatch / 1k tokens | Severe | Needle |
| --- | --- | ---: | ---: | ---: | ---: |
| Measurement environment | default | 17030 | 17.15 | **0** | **9 / 9** |
| Measurement environment | DSpark on | 16795 | 18.46 | **0** | — |
| Rebuilt environment (guide §2) | default | 16799 | 17.74 | **0** | **9 / 9** |

## Performance benchmark on MI325X

- Serving: TP8 / EP1, MXFP4 experts on FlyDSL exact a16w4 (`--moe-runner-backend auto`), FP8 E4M3 KV cache, page size **256**, static memory fraction **0.80**, chunked prefill **16384**, max running requests **136**, overlap scheduler on, CUDA graph for decode only, radix cache on. Launcher: [launch_server_flash.sh](launch_server_flash.sh) with default settings.
- Client: `sglang.bench_serving --backend sglang --dataset-name custom --request-rate inf`.
- Workload: `Salesforce/wikitext` `wikitext-103-raw-v1` text, seed **0**, tokenized corpus md5 `e7febad79977a341ba3179fd3673bc53`. All requests in a case share a prefix of length input × target cache, followed by a unique suffix; total input length is exact. The model continues the text freely.
- Cache control: `/flush_cache` before each case; for cache > 0, one request with the same prefix fills the cache first. One excluded warmup round per input length. Actual cache is the server-reported cached prompt tokens; prefixes are aligned to 256-token pages, so actual cache is 0.1–1.4 percentage points below target.
- Output tok/s and Total tok/s are aggregate for all eight GPUs. Total tok/s includes prompt tokens, including cached tokens, plus output tokens. TTFT is in seconds; TPOT is in milliseconds.

### Mixed serving: prefix-cache matrix

Concurrency **8**, **64 measured requests** per case.

#### 32K input

| ISL/OSL | Target cache | Actual cache | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success |
|---|---|---|---|---|---|---|---|---|
| 32K/512 | 0% | 0.00% | 8.93 | 24.73 | 32.03 | 230.32 | 14970.97 | 64/64 |
| 32K/512 | 30% | 29.22% | 6.39 | 21.82 | 27.06 | 270.16 | 17560.51 | 64/64 |
| 32K/512 | 60% | 59.08% | 3.74 | 19.62 | 23.11 | 328.45 | 21349.08 | 64/64 |
| 32K/512 | 90% | 88.60% | 1.23 | 17.45 | 18.44 | 416.16 | 27050.18 | 64/64 |
| 32K/1K | 0% | 0.00% | 8.92 | 20.73 | 24.48 | 310.80 | 10256.53 | 64/64 |
| 32K/1K | 30% | 29.22% | 6.38 | 19.76 | 22.05 | 338.37 | 11166.24 | 64/64 |
| 32K/1K | 60% | 59.08% | 3.74 | 18.27 | 20.01 | 387.55 | 12789.07 | 64/64 |
| 32K/1K | 90% | 88.60% | 1.22 | 17.22 | 17.70 | 441.88 | 14581.93 | 64/64 |
| 32K/2K | 0% | 0.00% | 8.93 | 18.83 | 20.70 | 375.05 | 6375.86 | 64/64 |
| 32K/2K | 30% | 29.22% | 6.37 | 18.17 | 19.45 | 397.87 | 6763.87 | 64/64 |
| 32K/2K | 60% | 59.08% | 3.73 | 17.61 | 18.46 | 425.62 | 7235.58 | 64/64 |
| 32K/2K | 90% | 88.60% | 1.22 | 17.10 | 17.34 | 456.20 | 7755.39 | 64/64 |

#### 64K input

| ISL/OSL | Target cache | Actual cache | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success |
|---|---|---|---|---|---|---|---|---|
| 64K/512 | 0% | 0.00% | 18.11 | 32.37 | 47.74 | 152.46 | 19667.72 | 64/64 |
| 64K/512 | 30% | 29.61% | 12.96 | 27.52 | 38.76 | 188.58 | 24326.89 | 64/64 |
| 64K/512 | 60% | 59.61% | 7.50 | 22.73 | 29.18 | 251.63 | 32459.71 | 64/64 |
| 64K/512 | 90% | 89.38% | 2.10 | 18.63 | 20.41 | 370.42 | 47784.35 | 64/64 |
| 64K/1K | 0% | 0.00% | 18.06 | 24.67 | 32.33 | 230.45 | 14979.02 | 64/64 |
| 64K/1K | 30% | 29.61% | 12.93 | 22.25 | 27.85 | 269.47 | 17515.59 | 64/64 |
| 64K/1K | 60% | 59.61% | 7.49 | 19.86 | 23.07 | 328.11 | 21327.42 | 64/64 |
| 64K/1K | 90% | 89.38% | 2.10 | 17.69 | 18.68 | 417.26 | 27122.11 | 64/64 |
| 64K/2K | 0% | 0.00% | 18.06 | 20.86 | 24.67 | 309.15 | 10201.98 | 64/64 |
| 64K/2K | 30% | 29.61% | 12.90 | 19.63 | 22.40 | 342.75 | 11310.89 | 64/64 |
| 64K/2K | 60% | 59.61% | 7.49 | 18.45 | 20.04 | 386.30 | 12747.76 | 64/64 |
| 64K/2K | 90% | 89.38% | 2.10 | 17.33 | 17.80 | 442.67 | 14608.07 | 64/64 |

#### 128K input

| ISL/OSL | Target cache | Actual cache | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success |
|---|---|---|---|---|---|---|---|---|
| 128K/512 | 0% | 0.00% | 37.34 | 49.00 | 80.79 | 88.62 | 22775.84 | 64/64 |
| 128K/512 | 30% | 29.81% | 26.88 | 39.41 | 62.38 | 114.71 | 29479.48 | 64/64 |
| 128K/512 | 60% | 59.81% | 15.64 | 29.72 | 42.68 | 167.08 | 42939.81 | 64/64 |
| 128K/512 | 90% | 89.77% | 4.18 | 20.02 | 23.88 | 315.62 | 81115.51 | 64/64 |
| 128K/1K | 0% | 0.00% | 37.31 | 33.03 | 48.89 | 149.08 | 19231.81 | 64/64 |
| 128K/1K | 30% | 29.81% | 26.80 | 28.21 | 39.66 | 184.61 | 23814.60 | 64/64 |
| 128K/1K | 60% | 59.81% | 15.62 | 23.36 | 29.81 | 246.70 | 31824.49 | 64/64 |
| 128K/1K | 90% | 89.77% | 4.17 | 18.56 | 20.49 | 376.89 | 48618.69 | 64/64 |
| 128K/2K | 0% | 0.00% | 37.25 | 25.06 | 32.98 | 226.28 | 14707.92 | 64/64 |
| 128K/2K | 30% | 29.81% | 26.75 | 22.64 | 28.33 | 264.96 | 17222.30 | 64/64 |
| 128K/2K | 60% | 59.81% | 15.61 | 20.25 | 23.46 | 322.84 | 20984.92 | 64/64 |
| 128K/2K | 90% | 89.77% | 4.17 | 17.83 | 18.77 | 417.30 | 27124.20 | 64/64 |

### Mixed serving: high concurrency

Cache 0%, concurrency 16 / 32 / 64, 4 × concurrency requests per case; otherwise the same as the matrix above. Concurrency 8 rows are copied from the matrix for comparison.

#### 32K input

| Concurrency | ISL/OSL | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success |
|---|---|---|---|---|---|---|---|
| 8 | 32K/512 | 8.93 | 24.73 | 32.03 | 230.32 | 14970.97 | 64/64 |
| 16 | 32K/512 | 16.86 | 35.49 | 49.52 | 294.22 | 19124.40 | 64/64 |
| 32 | 32K/512 | 32.64 | 54.93 | 82.32 | 350.87 | 22806.57 | 128/128 |
| 64 | 32K/512 | 65.18 | 93.70 | 149.64 | 387.50 | 25187.81 | 256/256 |
| 8 | 32K/1K | 8.92 | 20.73 | 24.48 | 310.80 | 10256.53 | 64/64 |
| 16 | 32K/1K | 16.87 | 27.20 | 34.24 | 437.30 | 14431.03 | 64/64 |
| 32 | 32K/1K | 32.62 | 38.01 | 51.69 | 569.93 | 18807.82 | 128/128 |
| 64 | 32K/1K | 65.09 | 59.08 | 87.01 | 675.08 | 22277.58 | 256/256 |
| 8 | 32K/2K | 8.93 | 18.83 | 20.70 | 375.05 | 6375.86 | 64/64 |
| 16 | 32K/2K | 16.85 | 23.09 | 26.59 | 575.91 | 9790.41 | 64/64 |
| 32 | 32K/2K | 32.55 | 29.46 | 36.30 | 830.78 | 14123.18 | 128/128 |
| 64 | 32K/2K | 64.96 | 41.73 | 55.70 | 1074.65 | 18269.12 | 256/256 |

#### 64K input

| Concurrency | ISL/OSL | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success |
|---|---|---|---|---|---|---|---|
| 8 | 64K/512 | 18.11 | 32.37 | 47.74 | 152.46 | 19667.72 | 64/64 |
| 16 | 64K/512 | 34.13 | 52.31 | 81.03 | 177.45 | 22890.73 | 64/64 |
| 32 | 64K/512 | 66.21 | 90.27 | 146.02 | 195.43 | 25211.03 | 128/128 |
| 64 | 64K/512 | 131.84 | 165.09 | 278.53 | 206.89 | 26689.10 | 256/256 |
| 8 | 64K/1K | 18.06 | 24.67 | 32.33 | 230.45 | 14979.02 | 64/64 |
| 16 | 64K/1K | 34.10 | 35.71 | 50.05 | 292.86 | 19036.08 | 64/64 |
| 32 | 64K/1K | 65.95 | 55.62 | 83.33 | 346.88 | 22547.29 | 128/128 |
| 64 | 64K/1K | 131.68 | 95.02 | 151.62 | 383.01 | 24895.44 | 256/256 |
| 8 | 64K/2K | 18.06 | 20.86 | 24.67 | 309.15 | 10201.98 | 64/64 |
| 16 | 64K/2K | 34.06 | 27.37 | 34.52 | 434.43 | 14336.33 | 64/64 |
| 32 | 64K/2K | 65.92 | 38.38 | 52.27 | 564.41 | 18625.47 | 128/128 |
| 64 | 64K/2K | 131.81 | 59.93 | 88.22 | 666.42 | 21991.98 | 256/256 |

#### 128K input

| Concurrency | ISL/OSL | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success |
|---|---|---|---|---|---|---|---|
| 8 | 128K/512 | 37.34 | 49.00 | 80.79 | 88.62 | 22775.84 | 64/64 |
| 16 | 128K/512 | 70.38 | 88.08 | 147.46 | 96.36 | 24763.40 | 64/64 |
| 32 | 128K/512 | 136.60 | 164.24 | 279.41 | 101.37 | 26053.25 | 128/128 |
| 64 | 128K/512 | 272.92 | 315.93 | 550.72 | 104.20 | 26780.12 | 256/256 |
| 8 | 128K/1K | 37.31 | 33.03 | 48.89 | 149.08 | 19231.81 | 64/64 |
| 16 | 128K/1K | 70.36 | 53.67 | 83.37 | 172.69 | 22277.20 | 64/64 |
| 32 | 128K/1K | 136.15 | 92.70 | 150.04 | 190.22 | 24537.85 | 128/128 |
| 64 | 128K/1K | 271.98 | 170.47 | 287.43 | 200.49 | 25862.70 | 256/256 |
| 8 | 128K/2K | 37.25 | 25.06 | 32.98 | 226.28 | 14707.92 | 64/64 |
| 16 | 128K/2K | 70.33 | 36.43 | 51.25 | 286.20 | 18603.21 | 64/64 |
| 32 | 128K/2K | 136.13 | 57.16 | 85.84 | 337.04 | 21907.81 | 128/128 |
| 64 | 128K/2K | 272.17 | 98.07 | 156.46 | 370.93 | 24110.71 | 256/256 |

## Pure prefill / pure decode

Prefill and decode are measured separately to estimate the capacity of prefill and decode nodes in a PD-disaggregated deployment. Server configuration as above.

- Pure prefill: the default server, output length 1 (TTFT ≈ request latency). Cache control as above. Requests per case = max(4 × concurrency, 32). *Prefill tok/s* = (input tokens − cached tokens) / duration.
- Pure decode: the default server plus `--disaggregation-mode decode --disaggregation-transfer-backend fake` ([pd_split/launch_decode_fake.sh](pd_split/launch_decode_fake.sh)); the client sends requests with `--fake-prefill`. The node skips prefill and KV transfer and allocates KV for the full input, so memory footprint and traffic match a real decode node. Requests per case = max(2 × concurrency, 16), cache ratio 0. At 20K input and concurrency 4 this method gives TPOT 16.36 ms vs 16.19 ms with real cached KV.

| Scenario | Pure prefill (output 1) | Pure decode (cache hit 100%) | Prefill SLO | Decode SLO |
| --- | --- | --- | --- | --- |
| 1 | input 32K / 64K / 128K × cache 0 / 30 / 60 / 90% | input 32K / 64K / 128K × output 512 / 1K / 2K | TTFT mean ≤ 8 s | TTFT mean ≤ 8 s and TPOT mean ≤ 50 ms |
| 2 | input 65536, cache 85% | input 65536, output 800 | TTFT mean ≤ 2 s, P50 ≤ 1.5 s, P90 ≤ 3.5 s, P95 ≤ 4 s, P99 ≤ 4.5 s | TPOT mean ≤ 8.33 ms |
| 3 | input 20480, cache 90% | input 20480, output 350 | TTFT P95 ≤ 7 s | TPOT P95 ≤ 30 ms |

### Scenario 1: pure prefill

Maximum concurrency that meets the scenario 1 SLO:

| Input | Cache 0% | Cache 30% | Cache 60% | Cache 90% |
|---|---|---|---|---|
| 32K | 8 | 8 | 16 | ≥ 32 |
| 64K | none (8.63 s at concurrency 4) | 4 | 8 | ≥ 32 |
| 128K | none (17.84 s at concurrency 4) | none (12.86 s at concurrency 4) | 4 | 16 |

Details:

| Input | Target cache | Concurrency | Actual cache | TTFT mean (s) | TTFT P90 (s) | Prefill tok/s | Success | SLO |
|---|---|---|---|---|---|---|---|---|
| 32K | 0% | 4 | 0.0% | 4.24 | 4.44 | 29535 | 32 | Pass |
| 32K | 0% | 8 | 0.0% | 7.95 | 8.91 | 29432 | 32 | Pass |
| 32K | 0% | 16 | 0.0% | 15.78 | 17.92 | 29348 | 64 | Fail: TTFT mean 15.78 s > 8 s |
| 32K | 0% | 32 | 0.0% | 31.50 | 35.88 | 29267 | 128 | Fail: TTFT mean 31.50 s > 8 s |
| 32K | 30% | 4 | 28.8% | 3.11 | 3.41 | 28978 | 32 | Pass |
| 32K | 30% | 8 | 28.8% | 5.80 | 6.75 | 29060 | 32 | Pass |
| 32K | 30% | 16 | 29.2% | 11.39 | 12.98 | 28988 | 64 | Fail: TTFT mean 11.39 s > 8 s |
| 32K | 30% | 32 | 29.5% | 22.53 | 25.50 | 28959 | 128 | Fail: TTFT mean 22.53 s > 8 s |
| 32K | 60% | 4 | 59.4% | 1.80 | 2.26 | 28691 | 32 | Pass |
| 32K | 60% | 8 | 59.4% | 3.38 | 3.96 | 28737 | 32 | Pass |
| 32K | 60% | 16 | 59.4% | 6.60 | 7.38 | 28832 | 64 | Pass |
| 32K | 60% | 32 | 59.4% | 13.07 | 14.83 | 28800 | 128 | Fail: TTFT mean 13.07 s > 8 s |
| 32K | 90% | 4 | 89.8% | 0.52 | 0.56 | 25104 | 32 | Pass |
| 32K | 90% | 8 | 89.8% | 0.95 | 0.99 | 26374 | 32 | Pass |
| 32K | 90% | 16 | 89.8% | 1.80 | 2.37 | 27301 | 64 | Pass |
| 32K | 90% | 32 | 89.8% | 3.49 | 4.15 | 27459 | 128 | Pass |
| 64K | 0% | 4 | 0.0% | 8.63 | 9.08 | 28971 | 32 | Fail: TTFT mean 8.63 s > 8 s |
| 64K | 0% | 8 | 0.0% | 16.17 | 18.17 | 28908 | 32 | Fail: TTFT mean 16.17 s > 8 s |
| 64K | 0% | 16 | 0.0% | 32.09 | 36.43 | 28865 | 64 | Fail: TTFT mean 32.09 s > 8 s |
| 64K | 0% | 32 | 0.0% | 63.99 | 72.91 | 28805 | 128 | Fail: TTFT mean 63.99 s > 8 s |
| 64K | 30% | 4 | 29.5% | 6.20 | 6.88 | 28531 | 32 | Pass |
| 64K | 30% | 8 | 29.5% | 11.62 | 13.23 | 28493 | 32 | Fail: TTFT mean 11.62 s > 8 s |
| 64K | 30% | 16 | 29.6% | 22.96 | 26.02 | 28460 | 64 | Fail: TTFT mean 22.96 s > 8 s |
| 64K | 30% | 32 | 29.6% | 45.66 | 51.94 | 28439 | 128 | Fail: TTFT mean 45.66 s > 8 s |
| 64K | 60% | 4 | 59.5% | 3.64 | 4.06 | 28200 | 32 | Pass |
| 64K | 60% | 8 | 59.5% | 6.82 | 7.57 | 28161 | 32 | Pass |
| 64K | 60% | 16 | 59.6% | 13.36 | 15.15 | 28159 | 64 | Fail: TTFT mean 13.36 s > 8 s |
| 64K | 60% | 32 | 59.7% | 26.49 | 30.35 | 28137 | 128 | Fail: TTFT mean 26.49 s > 8 s |
| 64K | 90% | 4 | 89.8% | 0.98 | 1.00 | 26350 | 32 | Pass |
| 64K | 90% | 8 | 89.8% | 1.84 | 2.38 | 26830 | 32 | Pass |
| 64K | 90% | 16 | 89.8% | 3.56 | 4.19 | 27088 | 64 | Pass |
| 64K | 90% | 32 | 89.8% | 6.96 | 7.80 | 27224 | 128 | Pass |
| 128K | 0% | 4 | 0.0% | 17.84 | 18.77 | 28017 | 32 | Fail: TTFT mean 17.84 s > 8 s |
| 128K | 0% | 8 | 0.0% | 33.39 | 37.57 | 27974 | 32 | Fail: TTFT mean 33.39 s > 8 s |
| 128K | 0% | 16 | 0.0% | 66.19 | 75.11 | 27977 | 64 | Fail: TTFT mean 66.19 s > 8 s |
| 128K | 0% | 32 | 0.0% | 132.02 | 150.43 | 27924 | 128 | Fail: TTFT mean 132.02 s > 8 s |
| 128K | 30% | 4 | 29.7% | 12.86 | 13.78 | 27396 | 32 | Fail: TTFT mean 12.86 s > 8 s |
| 128K | 30% | 8 | 29.7% | 24.04 | 26.98 | 27394 | 32 | Fail: TTFT mean 24.04 s > 8 s |
| 128K | 30% | 16 | 29.8% | 47.55 | 53.95 | 27376 | 64 | Fail: TTFT mean 47.55 s > 8 s |
| 128K | 30% | 32 | 29.8% | 94.80 | 108.21 | 27298 | 128 | Fail: TTFT mean 94.80 s > 8 s |
| 128K | 60% | 4 | 59.6% | 7.53 | 7.93 | 26880 | 32 | Pass |
| 128K | 60% | 8 | 59.6% | 14.12 | 15.87 | 26865 | 32 | Fail: TTFT mean 14.12 s > 8 s |
| 128K | 60% | 16 | 59.8% | 27.80 | 31.71 | 26842 | 64 | Fail: TTFT mean 27.80 s > 8 s |
| 128K | 60% | 32 | 59.9% | 55.24 | 63.04 | 26811 | 128 | Fail: TTFT mean 55.24 s > 8 s |
| 128K | 90% | 4 | 89.8% | 2.00 | 2.50 | 25931 | 32 | Pass |
| 128K | 90% | 8 | 89.8% | 3.75 | 4.40 | 25884 | 32 | Pass |
| 128K | 90% | 16 | 89.8% | 7.32 | 8.15 | 26006 | 64 | Pass |
| 128K | 90% | 32 | 89.8% | 14.49 | 16.41 | 25986 | 128 | Fail: TTFT mean 14.49 s > 8 s |

### Scenario 1: pure decode

| Input | Output | Concurrency | TTFT mean (s) | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Per-user tok/s | Success | SLO |
|---|---|---|---|---|---|---|---|---|---|---|
| 32K | 512 | 4 | 0.08 | 0.13 | 16.27 | 16.33 | 243 | 61.5 | 16 | Pass |
| 32K | 512 | 8 | 0.16 | 0.24 | 17.10 | 17.23 | 457 | 58.5 | 16 | Pass |
| 32K | 512 | 16 | 0.28 | 0.50 | 18.84 | 19.07 | 816 | 53.1 | 32 | Pass |
| 32K | 512 | 32 | 0.55 | 0.98 | 20.39 | 20.86 | 1463 | 49.0 | 64 | Pass |
| 32K | 1K | 4 | 0.08 | 0.13 | 16.22 | 16.27 | 245 | 61.7 | 16 | Pass |
| 32K | 1K | 8 | 0.17 | 0.24 | 17.13 | 17.22 | 461 | 58.4 | 16 | Pass |
| 32K | 1K | 16 | 0.29 | 0.50 | 18.93 | 19.08 | 828 | 52.8 | 32 | Pass |
| 32K | 1K | 32 | 0.56 | 0.99 | 20.62 | 20.90 | 1496 | 48.5 | 64 | Pass |
| 32K | 2K | 4 | 0.09 | 0.14 | 16.20 | 16.21 | 246 | 61.7 | 16 | Pass |
| 32K | 2K | 8 | 0.14 | 0.18 | 17.16 | 17.21 | 464 | 58.3 | 16 | Pass |
| 32K | 2K | 16 | 0.29 | 0.50 | 19.01 | 19.08 | 833 | 52.6 | 32 | Pass |
| 32K | 2K | 32 | 0.56 | 1.00 | 20.72 | 20.87 | 1517 | 48.3 | 64 | Pass |
| 64K | 512 | 4 | 0.11 | 0.17 | 16.23 | 16.30 | 243 | 61.6 | 16 | Pass |
| 64K | 512 | 8 | 0.23 | 0.34 | 17.12 | 17.27 | 451 | 58.4 | 16 | Pass |
| 64K | 512 | 16 | 0.38 | 0.64 | 18.89 | 19.18 | 804 | 52.9 | 32 | Pass |
| 64K | 512 | 32 | 0.57 | 0.78 | 20.56 | 21.42 | 1442 | 48.6 | 64 | Pass |
| 64K | 1K | 4 | 0.12 | 0.19 | 16.24 | 16.29 | 244 | 61.6 | 16 | Pass |
| 64K | 1K | 8 | 0.22 | 0.33 | 17.17 | 17.26 | 458 | 58.2 | 16 | Pass |
| 64K | 1K | 16 | 0.38 | 0.64 | 19.02 | 19.19 | 819 | 52.6 | 32 | Pass |
| 64K | 1K | 32 | 0.72 | 1.21 | 20.76 | 21.11 | 1471 | 48.2 | 64 | Pass |
| 64K | 2K | 4 | 0.12 | 0.18 | 16.25 | 16.28 | 245 | 61.5 | 16 | Pass |
| 64K | 2K | 8 | 0.23 | 0.35 | 17.23 | 17.26 | 460 | 58.1 | 16 | Pass |
| 64K | 2K | 16 | 0.42 | 0.70 | 19.09 | 19.18 | 826 | 52.4 | 32 | Pass |
| 64K | 2K | 32 | 0.75 | 1.29 | 20.93 | 21.13 | 1492 | 47.8 | 64 | Pass |
| 128K | 512 | 4 | 0.15 | 0.25 | 16.18 | 16.26 | 242 | 61.8 | 16 | Pass |
| 128K | 512 | 8 | 0.31 | 0.49 | 17.05 | 17.23 | 448 | 58.6 | 16 | Pass |
| 128K | 512 | 16 | 0.46 | 0.82 | 18.89 | 19.24 | 795 | 52.9 | 32 | Pass |
| 128K | 512 | 32 | 0.99 | 1.86 | 20.42 | 21.35 | 1382 | 49.0 | 64 | Pass |
| 128K | 1K | 4 | 0.15 | 0.24 | 16.21 | 16.26 | 244 | 61.7 | 16 | Pass |
| 128K | 1K | 8 | 0.31 | 0.49 | 17.18 | 17.27 | 455 | 58.2 | 16 | Pass |
| 128K | 1K | 16 | 0.53 | 0.95 | 19.25 | 19.46 | 801 | 52.0 | 32 | Pass |
| 128K | 1K | 32 | 1.05 | 1.98 | 20.78 | 21.27 | 1440 | 48.1 | 64 | Pass |
| 128K | 2K | 4 | 0.15 | 0.25 | 16.20 | 16.22 | 246 | 61.7 | 16 | Pass |
| 128K | 2K | 8 | 0.32 | 0.52 | 17.17 | 17.25 | 460 | 58.2 | 16 | Pass |
| 128K | 2K | 16 | 0.50 | 0.89 | 19.12 | 19.24 | 822 | 52.3 | 32 | Pass |
| 128K | 2K | 32 | 0.90 | 1.69 | 21.08 | 21.30 | 1476 | 47.4 | 64 | Pass |

### Scenario 2: input 65536

Pure prefill, cache 85%:

| Concurrency | Actual cache | TTFT mean (s) | P50 (s) | P90 (s) | P95 (s) | P99 (s) | Prefill tok/s | Success | SLO |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 84.8% | 1.40 | 1.43 | 1.81 | 1.81 | 1.81 | 27277 | 32 | Pass |
| 8 | 84.8% | 2.68 | 2.95 | 2.96 | 2.96 | 3.35 | 27426 | 32 | Fail: TTFT mean 2.68 s > 2 s, TTFT P50 2.95 s > 1.5 s |
| 16 | 84.8% | 5.20 | 5.90 | 5.92 | 5.92 | 6.08 | 27562 | 64 | Fail: TTFT mean 5.20 s > 2 s, TTFT P50 5.90 s > 1.5 s, TTFT P90 5.92 s > 3.5 s, TTFT P95 5.92 s > 4 s, TTFT P99 6.08 s > 4.5 s |
| 32 | 84.8% | 10.30 | 11.30 | 11.90 | 11.91 | 11.92 | 27501 | 128 | Fail: TTFT mean 10.30 s > 2 s, TTFT P50 11.30 s > 1.5 s, TTFT P90 11.90 s > 3.5 s, TTFT P95 11.91 s > 4 s, TTFT P99 11.92 s > 4.5 s |

Pure decode, output 800:

| Concurrency | TPOT mean (ms) | P50 (ms) | P90 (ms) | P95 (ms) | P99 (ms) | ITL P99 (ms) | Output tok/s | Per-user tok/s | Success | SLO |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 16.27 | 16.23 | 16.42 | 16.48 | 16.51 | 16.64 | 243 | 61.4 | 16 | Fail: TPOT mean 16.27 ms > 8.33 ms |
| 8 | 17.19 | 17.21 | 17.27 | 17.30 | 17.38 | 17.92 | 456 | 58.2 | 16 | Fail: TPOT mean 17.19 ms > 8.33 ms |
| 16 | 19.11 | 19.13 | 19.28 | 19.41 | 19.48 | 25.09 | 813 | 52.3 | 32 | Fail: TPOT mean 19.11 ms > 8.33 ms |
| 32 | 20.70 | 20.81 | 21.11 | 21.17 | 21.18 | 36.70 | 1458 | 48.3 | 64 | Fail: TPOT mean 20.70 ms > 8.33 ms |

### Scenario 3: input 20480

Pure prefill, cache 90%:

| Concurrency | Actual cache | TTFT mean (s) | P50 (s) | P90 (s) | P95 (s) | P99 (s) | Prefill tok/s | Success | SLO |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 90.0% | 0.35 | 0.34 | 0.35 | 0.41 | 0.41 | 23138 | 32 | Pass |
| 8 | 90.0% | 0.64 | 0.65 | 0.65 | 0.72 | 0.80 | 24535 | 32 | Pass |
| 16 | 90.0% | 1.15 | 1.21 | 1.21 | 1.49 | 1.49 | 26340 | 64 | Pass |
| 32 | 90.0% | 2.20 | 2.38 | 2.38 | 2.58 | 2.76 | 27111 | 128 | Pass |

Pure decode, output 350:

| Concurrency | TPOT mean (ms) | P50 (ms) | P90 (ms) | P95 (ms) | P99 (ms) | ITL P99 (ms) | Output tok/s | Per-user tok/s | Success | SLO |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 16.18 | 16.18 | 16.27 | 16.29 | 16.30 | 17.40 | 244 | 61.8 | 16 | Pass |
| 8 | 17.08 | 17.09 | 17.24 | 17.32 | 17.33 | 19.97 | 455 | 58.6 | 16 | Pass |
| 16 | 18.87 | 18.92 | 19.15 | 19.21 | 19.21 | 37.59 | 813 | 53.0 | 32 | Pass |
| 32 | 20.23 | 20.48 | 20.82 | 20.85 | 20.94 | 36.01 | 1462 | 49.4 | 64 | Pass |

## DSpark speculative decoding

- Server: the default server with `DSPARK=1` (block size 5, 6 tokens verified per step; draft MoE on Triton BF16). `dspark_config.json` is a copy of the model's `config.json`.
- Pure decode uses real cached KV (`METHOD=warm`): each case first runs the same prompts with output 16 to fill the radix cache, then runs the measured requests. Actual cache hit of the measured requests is 98.8–99.8%. "Off" values are the fake-prefill results above.
- Accept length is the mean number of tokens accepted per verification step, including the token produced by the verification step.

### Scenario 1: pure decode, DSpark off → on

| Input | Output | Concurrency | TPOT mean (ms): off → on | Change | TPOT P90 (ms): off → on | Output tok/s: off → on | Accept length | Actual cache | SLO (on) |
|---|---|---|---|---|---|---|---|---|---|
| 32K | 512 | 4 | 16.27 → **10.71** | -34% | 16.33 → 13.20 | 243 → 334 | 2.18 | 99.2% | Pass |
| 32K | 512 | 8 | 17.10 → **11.56** | -32% | 17.23 → 14.14 | 457 → 588 | 2.26 | 99.2% | Pass |
| 32K | 512 | 16 | 18.84 → **15.38** | -18% | 19.07 → 18.41 | 816 → 881 | 2.18 | 99.2% | Pass |
| 32K | 512 | 32 | 20.39 → **19.72** | -3% | 20.86 → 24.06 | 1463 → 1340 | 2.17 | 99.2% | Pass |
| 32K | 1K | 4 | 16.22 → **10.01** | -38% | 16.27 → 12.06 | 245 → 367 | 2.28 | 99.2% | Pass |
| 32K | 1K | 8 | 17.13 → **9.42** | -45% | 17.22 → 12.62 | 461 → 690 | 2.71 | 99.2% | Pass |
| 32K | 1K | 16 | 18.93 → **12.72** | -33% | 19.08 → 16.16 | 828 → 1031 | 2.52 | 99.2% | Pass |
| 32K | 1K | 32 | 20.62 → **16.19** | -21% | 20.90 → 21.70 | 1496 → 1577 | 2.49 | 99.2% | Pass |
| 32K | 2K | 4 | 16.20 → **7.74** | -52% | 16.21 → 10.98 | 246 → 458 | 2.93 | 99.2% | Pass |
| 32K | 2K | 8 | 17.16 → **8.31** | -52% | 17.21 → 12.08 | 464 → 808 | 3.04 | 99.2% | Pass |
| 32K | 2K | 16 | 19.01 → **10.68** | -44% | 19.08 → 15.08 | 833 → 1197 | 2.93 | 99.2% | Pass |
| 32K | 2K | 32 | 20.72 → **12.90** | -38% | 20.87 → 17.89 | 1517 → 1987 | 3.01 | 99.2% | Pass |
| 64K | 512 | 4 | 16.23 → **10.63** | -35% | 16.30 → 13.19 | 243 → 331 | 2.20 | 99.6% | Pass |
| 64K | 512 | 8 | 17.12 → **12.13** | -29% | 17.27 → 15.05 | 451 → 544 | 2.18 | 99.6% | Pass |
| 64K | 512 | 16 | 18.89 → **16.32** | -14% | 19.18 → 19.63 | 804 → 830 | 2.10 | 99.6% | Pass |
| 64K | 512 | 32 | 20.56 → **20.96** | +2% | 21.42 → 27.06 | 1442 → 1261 | 2.09 | 99.6% | Pass |
| 64K | 1K | 4 | 16.24 → **9.23** | -43% | 16.29 → 11.59 | 244 → 379 | 2.48 | 99.6% | Pass |
| 64K | 1K | 8 | 17.17 → **9.97** | -42% | 17.26 → 12.98 | 458 → 631 | 2.60 | 99.6% | Pass |
| 64K | 1K | 16 | 19.02 → **13.34** | -30% | 19.19 → 17.62 | 819 → 996 | 2.45 | 99.6% | Pass |
| 64K | 1K | 32 | 20.76 → **16.75** | -19% | 21.11 → 22.86 | 1471 → 1528 | 2.47 | 99.6% | Pass |
| 64K | 2K | 4 | 16.25 → **7.81** | -52% | 16.28 → 10.51 | 245 → 469 | 2.92 | 99.6% | Pass |
| 64K | 2K | 8 | 17.23 → **8.06** | -53% | 17.26 → 9.82 | 460 → 789 | 3.15 | 99.6% | Pass |
| 64K | 2K | 16 | 19.09 → **9.93** | -48% | 19.18 → 13.96 | 826 → 1304 | 3.20 | 99.6% | Pass |
| 64K | 2K | 32 | 20.93 → **13.29** | -37% | 21.13 → 18.68 | 1492 → 1937 | 3.00 | 99.6% | Pass |
| 128K | 512 | 4 | 16.18 → **11.21** | -31% | 16.26 → 13.36 | 242 → 304 | 2.10 | 99.8% | Pass |
| 128K | 512 | 8 | 17.05 → **13.66** | -20% | 17.23 → 15.62 | 448 → 502 | 1.98 | 99.8% | Pass |
| 128K | 512 | 16 | 18.89 → **17.12** | -9% | 19.24 → 20.12 | 795 → 775 | 2.07 | 99.8% | Pass |
| 128K | 512 | 32 | 20.42 → **21.93** | +7% | 21.35 → 27.69 | 1382 → 1213 | 2.15 | 99.8% | Pass |
| 128K | 1K | 4 | 16.21 → **10.23** | -37% | 16.26 → 12.26 | 244 → 362 | 2.28 | 99.8% | Pass |
| 128K | 1K | 8 | 17.18 → **10.09** | -41% | 17.27 → 13.63 | 455 → 605 | 2.61 | 99.8% | Pass |
| 128K | 1K | 16 | 19.25 → **13.32** | -31% | 19.46 → 17.54 | 801 → 969 | 2.55 | 99.8% | Pass |
| 128K | 1K | 32 | 20.78 → **17.81** | -14% | 21.27 → 23.17 | 1440 → 1465 | 2.47 | 99.8% | Pass |
| 128K | 2K | 4 | 16.20 → **8.21** | -49% | 16.22 → 10.55 | 246 → 450 | 2.80 | 99.8% | Pass |
| 128K | 2K | 8 | 17.17 → **8.35** | -51% | 17.25 → 11.28 | 460 → 791 | 3.11 | 99.8% | Pass |
| 128K | 2K | 16 | 19.12 → **10.73** | -44% | 19.24 → 14.27 | 822 → 1154 | 3.06 | 99.8% | Pass |
| 128K | 2K | 32 | 21.08 → **13.76** | -35% | 21.30 → 18.25 | 1476 → 1780 | 3.06 | 99.8% | Pass |

### Scenario 2: pure decode, DSpark off → on

| Concurrency | TPOT mean (ms): off → on | Change | P90 (ms) | P95 (ms) | ITL P99 (ms) | Output tok/s: off → on | Accept length | SLO |
|---|---|---|---|---|---|---|---|---|
| 4 | 16.27 → **9.42** | -42% | 12.15 | 12.40 | 23.35 | 243 → 367 | 2.45 | Fail: TPOT mean 9.42 ms > 8.33 ms |
| 8 | 17.19 → **11.99** | -30% | 14.23 | 14.84 | 27.73 | 456 → 584 | 2.16 | Fail: TPOT mean 11.99 ms > 8.33 ms |
| 16 | 19.11 → **13.96** | -27% | 19.02 | 19.58 | 63.02 | 813 → 903 | 2.40 | Fail: TPOT mean 13.96 ms > 8.33 ms |
| 32 | 20.70 → **19.30** | -7% | 24.36 | 25.26 | 75.53 | 1458 → 1397 | 2.19 | Fail: TPOT mean 19.30 ms > 8.33 ms |

### Scenario 3: pure decode, DSpark off → on

| Concurrency | TPOT mean (ms): off → on | Change | P90 (ms) | P95 (ms) | ITL P99 (ms) | Output tok/s: off → on | Accept length | SLO |
|---|---|---|---|---|---|---|---|---|
| 4 | 16.18 → **11.59** | -28% | 13.14 | 13.54 | 34.76 | 244 → 309 | 2.02 | Pass |
| 8 | 17.08 → **13.02** | -24% | 15.60 | 15.80 | 49.44 | 455 → 531 | 2.04 | Pass |
| 16 | 18.87 → **17.01** | -10% | 20.15 | 20.59 | 74.94 | 813 → 815 | 2.02 | Pass |
| 32 | 20.23 → **22.19** | +10% | 27.39 | 28.76 | 128.96 | 1462 → 1249 | 2.02 | Pass |

### Pure prefill with DSpark

All 56 pure prefill cases of scenarios 1–3 were re-run with DSpark on. TTFT mean changed by −1.9% to +0.9% (mean +0.05%), and the maximum concurrency that meets each SLO is unchanged. Raw data: `reference_results/pd_split/*_prefill_dspark*`.

## Reproduction

Use the [evaluation guide](dsv4.1-flash-evaluation-guide.md) for environment setup. From this folder, start a fresh server (guide §3), then:

```bash
# accuracy and mixed serving (guide §4–6)
TOKENIZER_MODEL=$MODEL python3 -I correctness_check.py flash_check
python3 -I needle_check.py flash_needle $MODEL .corpus_ids.json
./run_matrix.sh 64 results/flash_matrix.jsonl
./run_conc_sweep.sh results/flash_conc_sweep.jsonl
```

Pure prefill / pure decode and DSpark: guide §7 and §8.

The raw results and summaries behind every table are in [reference_results/](reference_results/):

| Table | Files |
| --- | --- |
| Accuracy | `accuracy/correctness_flash.json`, `accuracy/needle_flash.json`, `accuracy/correctness_flash_dspark.json` |
| Prefix-cache matrix | `mixed/flash_matrix.jsonl`, `mixed/flash_matrix_summary.{md,csv}` |
| High concurrency | `mixed/flash_conc_sweep.jsonl`, `mixed/flash_conc_sweep_summary.{md,csv}` |
| Scenario 1 | `pd_split/pure_prefill*`, `pd_split/pure_decode_fake*` |
| Scenario 2 | `pd_split/scen1_prefill*`, `pd_split/scen1_decode_fake*` |
| Scenario 3 | `pd_split/scen2_prefill*`, `pd_split/scen2_decode_fake*` |
| DSpark | `pd_split/*_dspark*` |
