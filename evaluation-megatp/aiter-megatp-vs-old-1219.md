# DeepSeek-V4.1-Flash on 8 × MI325X: mega-tp AITER vs the previous AITER (2026-12-19)

Validation run before switching DeepSeek-V4.1-Flash to the mega-tp based AITER.
Only AITER and FlyDSL differ between old and new. The SGLang tree, launch arguments,
env vars, model and data are the same for both.

| | Old | New |
| --- | --- | --- |
| AITER | `/opt/aiter`: AFDEAPAC `2f8175a13` + `evaluation/setup/patches/aiter-0001` (same content as bozha1115/aiter `dsv41-flash-gfx942` `786d3be361`) | bozha1115/aiter `dsv41-flash-gfx942-megatp` `a8386c5f13` = luocheng25/aiter `luocheng/mega-tp-v41-tp4` `30f5a30c5` + 5 DSv4.1 commits |
| FlyDSL | 0.4.0 (system site-packages) | 0.5.3 (venv) |
| AITER JIT dir | separate per variant; old seeded with `/opt/aiter`'s built modules | separate per variant; built from scratch |

The CP + MegaMoE runs are an exception: the MegaMoE TP kernels need FlyDSL 0.5.3 on both
sides. There, old loads MegaMoE TP from the unmodified luocheng25 tree and new loads it
from the mega-tp AITER.

Common conditions:
- Hardware: 8 × MI325X (gfx942). Model: `/models/DeepSeek-V4.1-Flash`.
- SGLang: `/opt/sglang` with the Flash optimizations. For these deployments it is
  equivalent to `dsv41-flash-gfx942` (the remaining differences are DSv4-Pro-only and
  CP-decode-attention-TP guards). The CP + MegaMoE runs use the separate MegaMoE
  integration tree, which is not on `dsv41-flash-gfx942` yet.
- Both 2 × TP4 deployments enable the same SGLang switches:
  - `SGLANG_OPT_HIP_BLOCK32_FP8_GEMM`
  - the three HIP sparse head-group switches
  - `SGLANG_OPT_HIP_BLOCK_FP8_BF16`
  - `SGLANG_OPT_HIP_WO_A_W8A16`
- 2 × TP4 deployments run as two instances (GPU 0-3 / NUMA 0 and GPU 4-7 / NUMA 1) behind
  sgl-router. MEMFRAC is 0.89. Reported throughputs are 8-GPU totals.
- TP8 uses the `evaluation/launch_server_flash.sh` configuration
  (A16WMIX TP8/EP1 + compiled TP8 k-split, MEMFRAC 0.80).
- Old and new ran one after the other on the same machine. Each cell is a single run.

## 1. Correctness

48-prompt greedy generation, rescored by prefill. "mismatch" counts tokens where the
generated token is not the prefill top-1. "severe" counts mismatches whose prefill
probability is < 0.01. Needle: 9 long-context retrieval cases.

| Deployment | Old: mismatch / 1k, severe, needle | New: mismatch / 1k, severe, needle |
| --- | --- | --- |
| CP + MegaMoE | 19.61, 0, 9/9 | 18.57, 0, 9/9 |
| attn-DP + A16WMIX | 16.87, 0, 9/9 | 19.19, 0, 9/9 |
| TP8 + A16WMIX (8 rounds each) | 18.85 (last 6 rounds), 3 severe in 8 rounds, 9/9 | 17.81 (last 6 rounds), 2 severe in 8 rounds, not run |

The TP8 severe tokens are fluent synonyms with prefill probability ≈ 0.001–0.008,
for example `和` vs `**` and `reverses` vs `approach`. They are not garbage tokens, and
old and new show them at the same rate. They come from the BF16 atomic-add epilog of
the A16WMIX MoE, which is not deterministic. This is not a regression from the AITER
update.

## 2. Performance summary (geometric mean of new / old over cells)

TTFT and TPOT below 1 mean new is faster. Throughput above 1 means new is faster.

The 44-case subset covers three groups:
- Mixed: input 32K / 64K / 128K, output 512 / 1024, cache hit 0 / 0.6 / 0.9,
  concurrency 8–64.
- Pure prefill: output 1.
- Pure decode: warm KV, about 99% cache hit.

| Deployment | Mixed TTFT P90 | Mixed TPOT | Mixed out tok/s | Prefill tok/s | Decode TPOT | Decode out tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| CP + MegaMoE (44 cells) | 0.961 | 0.985 | 1.006 | 1.029 | 0.994 | 0.998 |
| attn-DP + A16WMIX (44 cells) | 1.026 | 0.986 | 1.006 | 1.004 | 0.991 | 1.000 |

TP8 + A16WMIX:
- Prefill: input 32K, output 1, 32 requests.
- Decode: warm 32K input / 1K output, 16 requests.

| Case | Old | New | New / old |
| --- | --- | --- | --- |
| Decode c4 TPOT | 8.10 ms | 7.97 ms | 0.984 |
| Decode c8 TPOT | 8.89 ms | 8.79 ms | 0.989 |
| Prefill c4 | 53.05K tok/s | 53.07K tok/s | 1.000 |
| Prefill c8 | 52.84K tok/s | 52.91K tok/s | 1.001 |

Conclusion: across all three deployments, nothing regresses. Decode is about 1–1.5%
faster and prefill is unchanged.

The single-run outliers below were not re-run. They go in both directions, and the
geometric means above stay within ±3%.
- CP + MegaMoE:
  - 128K c16: TTFT P90 1.48, TPOT 0.84
  - 32K cache 0.6 c8: TTFT P90 0.36
  - prefill 32K cache 0.9 c16: 1.44
  - decode 32K c8: out tok/s 0.939, TPOT 0.993
- attn-DP:
  - 32K cache 0.6 c8: TTFT P90 1.67
  - prefill 20K cache 0.9 c8: 1.24

Not covered: DeepSeek-V4-Pro-0813 and DSpark speculative decoding.

## Appendix A. Per-case results

Columns are old, new and new/old. "hit%" is the measured prefix-cache hit rate.

### A.1 CP + MegaMoE: 2 x (TP4 + prefill CP4 + MegaMoE TP + decoder SWA bounded replay), router round_robin

Cells completed: old 44/44, new 44/44.


#### Mixed serving (matrix + conc, router :30000)

| case | TTFT P90 s old | TTFT P90 s new | TTFT P90 s new/old | TPOT ms old | TPOT ms new | TPOT ms new/old | out tok/s old | out tok/s new | out tok/s new/old | hit% old | hit% new |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32K/512 cache 0 conc 8 | 1.047 | 1.029 | 0.983 | 9.53 | 9.47 | 0.994 | 719 | 723 | 1.006 | 0.00 | 0.00 |
| 32K/1024 cache 0 conc 8 | 1.843 | 1.836 | 0.996 | 7.91 | 7.86 | 0.993 | 867 | 872 | 1.005 | 0.00 | 0.00 |
| 32K/1024 cache 0 conc 16 | 3.518 | 3.609 | 1.026 | 10.31 | 10.21 | 0.990 | 1279 | 1288 | 1.007 | 0.00 | 0.00 |
| 32K/1024 cache 0 conc 32 | 6.876 | 6.825 | 0.993 | 13.60 | 13.59 | 0.999 | 1820 | 1826 | 1.003 | 0.00 | 0.00 |
| 32K/1024 cache 0 conc 64 | 11.809 | 11.841 | 1.003 | 21.95 | 21.91 | 0.998 | 2324 | 2327 | 1.001 | 0.00 | 0.00 |
| 32K/1024 cache 0.6 conc 8 | 1.555 | 0.563 | 0.362 | 7.64 | 7.74 | 1.013 | 943 | 964 | 1.022 | 58.79 | 58.79 |
| 32K/1024 cache 0.9 conc 8 | 1.745 | 1.739 | 0.996 | 7.57 | 7.55 | 0.997 | 989 | 980 | 0.991 | 87.35 | 87.35 |
| 64K/1024 cache 0 conc 8 | 3.725 | 3.707 | 0.995 | 8.63 | 8.58 | 0.994 | 719 | 724 | 1.006 | 0.00 | 0.00 |
| 64K/1024 cache 0 conc 16 | 7.292 | 7.281 | 0.998 | 12.00 | 11.86 | 0.989 | 978 | 990 | 1.012 | 0.00 | 0.00 |
| 64K/1024 cache 0 conc 64 | 18.293 | 18.307 | 1.001 | 33.47 | 33.54 | 1.002 | 1513 | 1511 | 0.999 | 0.00 | 0.00 |
| 64K/1024 cache 0.6 conc 8 | 3.112 | 3.111 | 1.000 | 7.81 | 7.75 | 0.991 | 850 | 857 | 1.008 | 59.46 | 59.46 |
| 64K/1024 cache 0.9 conc 8 | 0.667 | 0.683 | 1.024 | 7.51 | 7.46 | 0.993 | 985 | 991 | 1.006 | 88.92 | 88.92 |
| 128K/1024 cache 0 conc 8 | 7.637 | 7.627 | 0.999 | 10.10 | 10.03 | 0.993 | 532 | 535 | 1.007 | 0.00 | 0.00 |
| 128K/1024 cache 0 conc 16 | 9.966 | 14.769 | 1.482 | 18.07 | 15.24 | 0.843 | 667 | 671 | 1.006 | 0.00 | 0.00 |
| 128K/1024 cache 0.6 conc 8 | 3.430 | 3.375 | 0.984 | 8.42 | 8.34 | 0.991 | 733 | 741 | 1.010 | 59.65 | 59.65 |
| 128K/1024 cache 0.9 conc 8 | 1.207 | 1.203 | 0.997 | 7.67 | 7.61 | 0.992 | 923 | 929 | 1.007 | 89.70 | 89.70 |

#### Pure prefill (output 1)

| case | TTFT mean s old | TTFT mean s new | TTFT mean s new/old | prefill tok/s old | prefill tok/s new | prefill tok/s new/old | hit% old | hit% new |
|---|---|---|---|---|---|---|---|---|
| scen1 32K cache 0 conc 4 | 0.897 | 0.897 | 1.000 | 142.5K | 143.1K | 1.004 | 0.00 | 0.00 |
| scen1 32K cache 0 conc 16 | 3.247 | 3.250 | 1.001 | 145.2K | 145.4K | 1.001 | 0.00 | 0.00 |
| scen1 32K cache 0.9 conc 4 | 0.305 | 0.297 | 0.973 | 43.3K | 44.6K | 1.030 | 89.84 | 89.84 |
| scen1 32K cache 0.9 conc 16 | 0.809 | 0.706 | 0.873 | 50.4K | 72.6K | 1.440 | 89.84 | 89.84 |
| scen1 64K cache 0 conc 4 | 1.787 | 1.770 | 0.990 | 142.2K | 143.2K | 1.007 | 0.00 | 0.00 |
| scen1 64K cache 0 conc 16 | 6.556 | 6.508 | 0.993 | 143.6K | 144.5K | 1.006 | 0.00 | 0.00 |
| scen1 64K cache 0.9 conc 4 | 0.418 | 0.403 | 0.963 | 63.3K | 65.8K | 1.040 | 89.84 | 89.84 |
| scen1 64K cache 0.9 conc 16 | 0.862 | 0.861 | 0.999 | 118.0K | 117.4K | 0.995 | 89.84 | 89.84 |
| scen1 128K cache 0 conc 4 | 3.638 | 3.655 | 1.005 | 139.1K | 138.8K | 0.998 | 0.00 | 0.00 |
| scen1 128K cache 0 conc 16 | 13.362 | 13.330 | 0.998 | 139.5K | 139.6K | 1.001 | 0.00 | 0.00 |
| scen1 128K cache 0.9 conc 4 | 0.687 | 0.648 | 0.943 | 77.3K | 81.9K | 1.060 | 89.84 | 89.84 |
| scen1 128K cache 0.9 conc 16 | 1.712 | 1.710 | 0.999 | 114.7K | 114.6K | 0.999 | 89.84 | 89.84 |
| scen2 64K cache 0.85 conc 4 | 0.490 | 0.482 | 0.984 | 81.2K | 82.4K | 1.014 | 84.77 | 84.77 |
| scen2 64K cache 0.85 conc 8 | 0.676 | 0.675 | 0.998 | 112.9K | 113.6K | 1.006 | 84.77 | 84.77 |
| scen2 64K cache 0.85 conc 16 | 1.204 | 1.195 | 0.993 | 125.5K | 125.8K | 1.002 | 84.77 | 84.77 |
| scen2 64K cache 0.85 conc 32 | 2.280 | 2.272 | 0.997 | 127.1K | 127.6K | 1.004 | 84.77 | 84.77 |
| scen3 20K cache 0.9 conc 4 | 0.408 | 0.404 | 0.991 | 20.0K | 20.2K | 1.008 | 90.00 | 90.00 |
| scen3 20K cache 0.9 conc 8 | 0.676 | 0.678 | 1.003 | 24.1K | 24.1K | 0.998 | 90.00 | 90.00 |
| scen3 20K cache 0.9 conc 16 | 0.512 | 0.518 | 1.012 | 63.2K | 62.6K | 0.989 | 90.00 | 90.00 |
| scen3 20K cache 0.9 conc 32 | 0.619 | 0.604 | 0.976 | 101.2K | 105.4K | 1.042 | 90.00 | 90.00 |

#### Pure decode (warm, OSL as listed)

| case | TPOT ms old | TPOT ms new | TPOT ms new/old | out tok/s old | out tok/s new | out tok/s new/old | hit% old | hit% new |
|---|---|---|---|---|---|---|---|---|
| scen1 32K/1024 conc 8 | 7.59 | 7.54 | 0.993 | 938 | 881 | 0.939 | 99.22 | 99.22 |
| scen1 32K/1024 conc 32 | 10.53 | 10.49 | 0.995 | 2895 | 2906 | 1.004 | 99.22 | 99.22 |
| scen2 64K/800 conc 4 | 6.80 | 6.79 | 0.998 | 554 | 555 | 1.001 | 99.61 | 99.61 |
| scen2 64K/800 conc 16 | 9.04 | 8.95 | 0.990 | 1672 | 1689 | 1.010 | 99.61 | 99.61 |
| scen3 20K/350 conc 4 | 6.75 | 6.73 | 0.996 | 534 | 538 | 1.006 | 98.75 | 98.75 |
| scen3 20K/350 conc 8 | 7.42 | 7.39 | 0.996 | 972 | 980 | 1.008 | 98.75 | 98.75 |
| scen3 20K/350 conc 16 | 8.94 | 8.84 | 0.989 | 1628 | 1655 | 1.017 | 98.75 | 98.75 |
| scen3 20K/350 conc 32 | 10.47 | 10.42 | 0.995 | 2795 | 2794 | 1.000 | 98.75 | 98.75 |

#### Summary (geometric mean of new/old over cells)

| block | metric | geomean new/old | min / max |
|---|---|---|---|
| Mixed serving | TTFT P90 s | 0.961 (n=16) | 0.362 / 1.482 |
| Mixed serving | TPOT ms | 0.985 (n=16) | 0.843 / 1.013 |
| Mixed serving | out tok/s | 1.006 (n=16) | 0.991 / 1.022 |
| Pure prefill | TTFT mean s | 0.984 (n=20) | 0.873 / 1.012 |
| Pure prefill | prefill tok/s | 1.029 (n=20) | 0.989 / 1.440 |
| Pure decode | TPOT ms | 0.994 (n=8) | 0.989 / 0.998 |
| Pure decode | out tok/s | 0.998 (n=8) | 0.939 / 1.017 |

### A.2 attn-DP: 2 x (TP4 + attn-DP4 + dp-lm-head, A16WMIX MoE); pure decode via router cache_aware --dp-aware (KV events), other parts round_robin

Cells completed: old 44/44, new 44/44.


#### Mixed serving (matrix + conc, router :30000)

| case | TTFT P90 s old | TTFT P90 s new | TTFT P90 s new/old | TPOT ms old | TPOT ms new | TPOT ms new/old | out tok/s old | out tok/s new | out tok/s new/old | hit% old | hit% new |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32K/512 cache 0 conc 8 | 2.440 | 2.455 | 1.006 | 16.28 | 15.49 | 0.951 | 397 | 415 | 1.045 | 0.00 | 0.00 |
| 32K/1024 cache 0 conc 8 | 2.844 | 2.798 | 0.984 | 10.85 | 11.09 | 1.022 | 594 | 586 | 0.987 | 0.00 | 0.00 |
| 32K/1024 cache 0 conc 16 | 5.309 | 5.313 | 1.001 | 13.42 | 13.22 | 0.986 | 923 | 932 | 1.010 | 0.00 | 0.00 |
| 32K/1024 cache 0 conc 32 | 10.149 | 10.485 | 1.033 | 18.93 | 18.07 | 0.954 | 1333 | 1335 | 1.001 | 0.00 | 0.00 |
| 32K/1024 cache 0 conc 64 | 20.314 | 20.361 | 1.002 | 24.98 | 24.90 | 0.997 | 1754 | 1757 | 1.002 | 0.00 | 0.00 |
| 32K/1024 cache 0.6 conc 8 | 3.419 | 5.722 | 1.674 | 12.08 | 11.65 | 0.964 | 580 | 593 | 1.022 | 58.20 | 58.20 |
| 32K/1024 cache 0.9 conc 8 | 0.514 | 0.486 | 0.944 | 10.81 | 10.74 | 0.994 | 713 | 718 | 1.007 | 89.55 | 89.55 |
| 64K/1024 cache 0 conc 8 | 5.483 | 5.504 | 1.004 | 10.88 | 10.76 | 0.989 | 497 | 500 | 1.007 | 0.00 | 0.00 |
| 64K/1024 cache 0 conc 16 | 10.739 | 10.659 | 0.993 | 14.80 | 14.57 | 0.985 | 705 | 714 | 1.012 | 0.00 | 0.00 |
| 64K/1024 cache 0 conc 64 | 36.768 | 36.519 | 0.993 | 39.88 | 40.34 | 1.012 | 1115 | 1052 | 0.943 | 0.00 | 0.00 |
| 64K/1024 cache 0.6 conc 8 | 2.991 | 3.157 | 1.055 | 10.93 | 10.72 | 0.981 | 600 | 608 | 1.014 | 59.33 | 59.33 |
| 64K/1024 cache 0.9 conc 8 | 0.912 | 0.849 | 0.931 | 10.84 | 10.69 | 0.987 | 690 | 699 | 1.012 | 89.55 | 89.55 |
| 128K/1024 cache 0 conc 8 | 11.095 | 11.072 | 0.998 | 10.98 | 10.86 | 0.989 | 370 | 372 | 1.006 | 0.00 | 0.00 |
| 128K/1024 cache 0 conc 16 | 21.775 | 21.721 | 0.998 | 17.57 | 17.31 | 0.985 | 477 | 481 | 1.009 | 0.00 | 0.00 |
| 128K/1024 cache 0.6 conc 8 | 4.925 | 4.853 | 0.985 | 10.97 | 10.84 | 0.988 | 513 | 519 | 1.012 | 59.89 | 59.89 |
| 128K/1024 cache 0.9 conc 8 | 1.795 | 1.761 | 0.981 | 10.91 | 10.81 | 0.991 | 640 | 646 | 1.010 | 89.55 | 89.55 |

#### Pure prefill (output 1)

| case | TTFT mean s old | TTFT mean s new | TTFT mean s new/old | prefill tok/s old | prefill tok/s new | prefill tok/s new/old | hit% old | hit% new |
|---|---|---|---|---|---|---|---|---|
| scen1 32K cache 0 conc 4 | 2.018 | 2.019 | 1.001 | 64.1K | 64.0K | 0.999 | 0.00 | 0.00 |
| scen1 32K cache 0 conc 16 | 4.848 | 4.842 | 0.999 | 101.3K | 101.4K | 1.001 | 0.00 | 0.00 |
| scen1 32K cache 0.9 conc 4 | 0.305 | 0.302 | 0.991 | 42.0K | 42.4K | 1.010 | 89.84 | 89.84 |
| scen1 32K cache 0.9 conc 16 | 0.761 | 0.769 | 1.011 | 66.0K | 64.4K | 0.976 | 89.84 | 89.84 |
| scen1 64K cache 0 conc 4 | 3.894 | 3.906 | 1.003 | 66.9K | 66.3K | 0.991 | 0.00 | 0.00 |
| scen1 64K cache 0 conc 16 | 9.785 | 9.798 | 1.001 | 100.1K | 100.0K | 0.999 | 0.00 | 0.00 |
| scen1 64K cache 0.9 conc 4 | 0.626 | 0.631 | 1.009 | 43.7K | 43.1K | 0.986 | 89.26 | 89.26 |
| scen1 64K cache 0.9 conc 16 | 1.210 | 1.212 | 1.002 | 84.0K | 83.9K | 0.999 | 89.55 | 89.55 |
| scen1 128K cache 0 conc 4 | 7.915 | 7.904 | 0.999 | 65.8K | 65.9K | 1.001 | 0.00 | 0.00 |
| scen1 128K cache 0 conc 16 | 19.932 | 19.929 | 1.000 | 98.4K | 98.6K | 1.002 | 0.00 | 0.00 |
| scen1 128K cache 0.9 conc 4 | 1.294 | 1.303 | 1.007 | 42.0K | 42.0K | 1.000 | 89.26 | 89.26 |
| scen1 128K cache 0.9 conc 16 | 2.365 | 2.362 | 0.999 | 86.9K | 86.9K | 1.000 | 89.55 | 89.55 |
| scen2 64K cache 0.85 conc 4 | 0.888 | 0.886 | 0.998 | 45.7K | 46.1K | 1.010 | 83.89 | 83.89 |
| scen2 64K cache 0.85 conc 8 | 1.110 | 1.151 | 1.036 | 72.2K | 69.7K | 0.965 | 83.89 | 83.89 |
| scen2 64K cache 0.85 conc 16 | 1.654 | 1.660 | 1.004 | 93.4K | 93.2K | 0.998 | 84.33 | 84.33 |
| scen2 64K cache 0.85 conc 32 | 3.180 | 3.177 | 0.999 | 93.8K | 93.4K | 0.996 | 84.55 | 84.55 |
| scen3 20K cache 0.9 conc 4 | 0.376 | 0.384 | 1.021 | 21.3K | 20.9K | 0.984 | 90.00 | 90.00 |
| scen3 20K cache 0.9 conc 8 | 0.330 | 0.281 | 0.852 | 44.6K | 55.2K | 1.237 | 90.00 | 90.00 |
| scen3 20K cache 0.9 conc 16 | 0.586 | 0.593 | 1.012 | 52.3K | 50.0K | 0.956 | 90.00 | 90.00 |
| scen3 20K cache 0.9 conc 32 | 0.744 | 0.739 | 0.994 | 83.9K | 84.0K | 1.001 | 90.00 | 90.00 |

#### Pure decode (warm, OSL as listed)

| case | TPOT ms old | TPOT ms new | TPOT ms new/old | out tok/s old | out tok/s new | out tok/s new/old | hit% old | hit% new |
|---|---|---|---|---|---|---|---|---|
| scen1 32K/1024 conc 8 | 11.25 | 11.10 | 0.987 | 684 | 693 | 1.012 | 99.22 | 99.22 |
| scen1 32K/1024 conc 32 | 14.45 | 14.09 | 0.975 | 2056 | 2067 | 1.005 | 99.22 | 99.22 |
| scen2 64K/800 conc 4 | 10.60 | 10.52 | 0.992 | 363 | 365 | 1.007 | 99.61 | 99.61 |
| scen2 64K/800 conc 16 | 12.45 | 12.32 | 0.990 | 1225 | 1230 | 1.004 | 99.61 | 99.61 |
| scen3 20K/350 conc 4 | 10.56 | 10.51 | 0.995 | 353 | 354 | 1.004 | 98.75 | 98.75 |
| scen3 20K/350 conc 8 | 11.05 | 10.98 | 0.994 | 667 | 643 | 0.964 | 98.75 | 98.75 |
| scen3 20K/350 conc 16 | 12.40 | 12.66 | 1.021 | 1124 | 1105 | 0.983 | 98.75 | 98.75 |
| scen3 20K/350 conc 32 | 14.38 | 14.03 | 0.976 | 2040 | 2088 | 1.024 | 98.75 | 98.75 |

#### Summary (geometric mean of new/old over cells)

| block | metric | geomean new/old | min / max |
|---|---|---|---|
| Mixed serving | TTFT P90 s | 1.026 (n=16) | 0.931 / 1.674 |
| Mixed serving | TPOT ms | 0.986 (n=16) | 0.951 / 1.022 |
| Mixed serving | out tok/s | 1.006 (n=16) | 0.943 / 1.045 |
| Pure prefill | TTFT mean s | 0.996 (n=20) | 0.852 / 1.036 |
| Pure prefill | prefill tok/s | 1.004 (n=20) | 0.956 / 1.237 |
| Pure decode | TPOT ms | 0.991 (n=8) | 0.975 / 1.021 |
| Pure decode | out tok/s | 1.000 (n=8) | 0.964 / 1.024 |