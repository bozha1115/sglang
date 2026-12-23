## DeepSeek-V4.1-Flash Evaluation Guide on MI325X

**Base docker image:** `ubuntu:22.04`

**Target model:** [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

| Script | Purpose |
| --- | --- |
| `setup/setup_env.sh` | Install ROCm 10.0.0, PyTorch 2.12.0, SGLang, AITER and dependencies in the base container |
| `setup/verify_env.sh` | Check versions, source commits, GPUs, imports and the launcher |
| `launch_server_flash.sh` | Launch DeepSeek-V4.1-Flash, TP8 / EP1, port 30000 |
| `gen_dataset.py` | Generate the benchmark prompts (shared prefix + unique suffix) |
| `correctness_check.py` | Accuracy check: greedy generation re-scored by prefill |
| `needle_check.py` | Accuracy check: long-context needle retrieval at 32K / 64K / 128K |
| `run_matrix.sh` | Prefix-cache performance matrix, 36 cases |
| `run_conc_sweep.sh` | High-concurrency sweep at cache 0%, 27 cases |
| `summarize_matrix.py` | Summarize matrix results into Markdown / CSV |
| `pd_split/` | Pure prefill / pure decode benchmarks (scenarios 1–3, DSpark) |
| `mooncake-rdma-setup-guide.md` | Generic Mooncake RDMA (ROCm/HIP) build, install, and 2-node verification guide (EN) |
| `BUILD_MOONCAKE.md` | Detailed Mooncake ROCm/HIP build, rebuild, and troubleshooting guide (ZH) |
| `run_pd_full.sh` | Unattended runner for 2-node 1P1D full suite (Pre-flight check + Needle + Matrix + High-Conc + Scenarios 1–3; supports `SUFFIX`) |
| `launch_server_pro.sh` | Launch DeepSeek-V4-Pro-0813; see the [Pro guide](dsv4-pro-0813-evaluation-guide.md) |
| `setup/opt_scripts/server_dsv41flash_tp4_cp_megamoe.sh` | Prefill validation: one TP4 instance with prefill CP + decode attention TP + MegaMoE TP (section 10) |
| `../evaluation-megatp/` | Separate newer AITER / FlyDSL venv setup and Flash / Pro MegaMoE launchers; see its [README](../evaluation-megatp/README.md) |

All commands below run from `sglang/evaluation` unless noted otherwise.

### 1. Start docker container

```bash
docker run -it --name dsv4-flash-mi325x --ipc=host --network=host --privileged --security-opt seccomp=unconfined \
  --cap-add=CAP_SYS_ADMIN --cap-add=SYS_PTRACE --device=/dev/kfd --device=/dev/dri --device=/dev/mem \
  -v $HOME:/root/workspace -v /data/models:/models ubuntu:22.04
```

Replace `/data/models` with the host directory that contains `DeepSeek-V4.1-Flash`. The scripts default to `/models/DeepSeek-V4.1-Flash`; set `MODEL=...` for another path.

### 2. Setup evaluation environment

In the container, clone this branch and install the environment:

```bash
apt-get update && apt-get install -y git ca-certificates
cd /root/workspace
git clone https://github.com/bozha1115/sglang -b dsv41-flash-gfx942
cd sglang/evaluation
bash setup/setup_env.sh 2>&1 | tee setup_env.log
source /opt/dsv4/env.sh
bash setup/verify_env.sh          # last line must be: ALL CHECKS PASSED
```

**Save the image (required).** As soon as `verify_env.sh` passes for the first time, run on the host (not in the container):

```bash
docker commit dsv4-flash-mi325x dsv4-flash-mi325x:env
```

Everything `setup_env.sh` installs lives only inside this container; if the container is removed, the setup has to be run again. Start later containers from the saved image; the environment from `/opt/dsv4/env.sh` is loaded automatically:

```bash
docker run -it --name dsv4-flash-mi325x-2 --ipc=host --network=host --privileged --security-opt seccomp=unconfined \
  --cap-add=CAP_SYS_ADMIN --cap-add=SYS_PTRACE --device=/dev/kfd --device=/dev/dri --device=/dev/mem \
  -v $HOME:/root/workspace -v /data/models:/models dsv4-flash-mi325x:env
```

`setup_env.sh` installs:

| Component | Version / source | Location |
| --- | --- | --- |
| Python | 3.10 (Ubuntu 22.04 system Python) | `/usr/bin/python3` |
| ROCm | `rocm-sdk` 10.0.0 from `https://stable.repo.amd.com/rocm/whl-next/` | `/opt/rocm` |
| PyTorch / Triton | torch 2.12.0+rocm10.0.0, torchvision 0.27.0, torchaudio 2.11.0, triton 3.8.0+git4cff872c | system site-packages |
| AITER | `https://github.com/AFDEAPAC/aiter` @ `2f8175a13` + `setup/patches/aiter-0001-*.patch` | `/opt/aiter` |
| SGLang | `https://github.com/AFDEAPAC/sglang` @ `3a2925fee` + `setup/patches/sglang-0001-*.patch` | `/opt/sglang` |
| sgl-kernel | built from `/opt/sglang` | system site-packages |
| fast-hadamard-transform | `https://github.com/jeffdaily/fast-hadamard-transform` @ `46efb7d7` | `/opt/fast-hadamard-transform` |
| Others | flydsl 0.4.0, transformers 5.12.1, xgrammar 0.2.1, deepseek-recipe 0.2.0 | system site-packages |
| Other launchers | `setup/opt_scripts/` (TP4, V4-Flash, V4-Pro, sweep, prefill validation) | `/opt/scripts` |
| FlyDSL 0.5.3 (section 10 only) | PyPI `flydsl==0.5.3`, `pip install --target`; only the section 10 launcher puts it on `PYTHONPATH` | `/opt/flydsl053` |
| MegaMoE TP kernels (section 10 only) | `https://github.com/luocheng25/aiter` @ `30f5a30c5` (M25); Python sources only, not built or installed | `/opt/aiter-megatp-m25` |

Options (set before the command): `SGLANG_COMMIT`, `AITER_COMMIT`, `SGLANG_REPO`, `APPLY_PATCHES=0` (skip `sglang-0001` / `aiter-0001`), `WITH_MEGATP=0` (skip the section 10 dependencies in `/opt/flydsl053` and `/opt/aiter-megatp-m25`; also set it when running `verify_env.sh`), `MEGATP_AITER_SRC`, `MEGATP_AITER_REPO`, `MEGATP_AITER_COMMIT`, `FLYDSL053_VERSION`, `MAX_JOBS` (default 64). Reuse the version/path overrides in the verification shell. Pro uses `/opt/sglang` with the commit specified in the [Pro guide](dsv4-pro-0813-evaluation-guide.md), not an additional `/opt/sglang-dev` worktree. The independent `evaluation-megatp/setup_aiter_megatp.sh` keeps its newer AITER in `/opt/aiter-megatp` and FlyDSL in `/opt/venv-megatp`; these are not overwritten by this setup. The script can be re-run; finished steps are skipped. Behind a proxy, export `http_proxy` / `https_proxy` first. If huggingface.co is not reachable, export `HF_ENDPOINT=https://hf-mirror.com`.

Disable NUMA balancing on the host before benchmarking:

```bash
sudo sh -c 'echo 0 > /proc/sys/kernel/numa_balancing'
```

### 3. Launch SGLang server

```bash
mkdir -p logs results data
./launch_server_flash.sh > logs/server_flash.log 2>&1 &
until curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; do sleep 10; done   # wait until this returns
grep "The server is fired up and ready to roll" logs/server_flash.log
```

**The server is up only after the `until` command has finished.** Do not start the next steps while it is still running. The loop polls `/health` every 10 s and finishes when `/health` answers HTTP 200, which happens at the same time as the log line **`The server is fired up and ready to roll!`**. Before that, the log already shows `Uvicorn running on http://127.0.0.1:30000`, but warmup is still running and `/health` returns 503 — the server is not up yet. Follow progress with `tail -f logs/server_flash.log`. If the loop never ends, check whether the server process is still alive (`pgrep -f sglang.launch_server`) and look for errors at the end of the log.

The first launch JIT-compiles the AITER kernels into `/opt/aiter/aiter/jit/`, so it takes much longer than later launches. After the first successful launch, save the container again on the host so that later containers skip this compilation:

```bash
docker commit dsv4-flash-mi325x dsv4-flash-mi325x:sglang_3a2925fe_aiter_2f8175a1
```

Defaults: TP8 / EP1, MXFP4 experts on FlyDSL exact a16w4, `--mem-fraction-static 0.80`, chunked prefill 16384, max running requests 136, overlap scheduler on, CUDA graph for decode only, radix cache on. Every setting can be overridden by an environment variable (see the header of `launch_server_flash.sh`). `SGLANG_LAUNCHER_DRY_RUN=1 ./launch_server_flash.sh` prints the resolved command and environment without using a GPU.

Run the following steps in a second terminal from the same folder.

### 4. Generate benchmark data

```bash
mkdir -p data
MODEL=/models/DeepSeek-V4.1-Flash
for ISL in 32768 65536 131072; do
  for C in 0 0.3 0.6 0.9; do
    python3 gen_dataset.py --model $MODEL --input-len $ISL --cache-ratio $C \
      --num-prompts 64 --out data/in$((ISL/1024))k_c${C}.jsonl
  done
done
md5sum .corpus_ids.json
```

Each case produces `data/in{K}k_c{C}.jsonl` (64 measured prompts) and `data/in{K}k_c{C}_warmup.jsonl` (1 prompt that writes the shared prefix into the cache). Seed 0 is fixed.

The text comes from the Hugging Face dataset `Salesforce/wikitext` (`wikitext-103-raw-v1`):

- The first run downloads it and stores the tokenized corpus as `.corpus_ids.json` in this folder. Later runs reuse the file and do not download again.
- **The download is not pinned to a dataset revision.** If the dataset changes upstream, a new download yields a different corpus and different prompts, and the results are not directly comparable.
- The reference results were generated from a corpus with md5 `e7febad79977a341ba3179fd3673bc53`. Compare the `md5sum` above with it. To compare several runs, keep the same `.corpus_ids.json`.

### 5. Run accuracy verification

```bash
TOKENIZER_MODEL=$MODEL python3 -I correctness_check.py flash_check
python3 -I needle_check.py flash_needle $MODEL .corpus_ids.json
```

Results: `results/correctness_flash_check.json` and `results/needle_flash_needle.json`. The greedy re-check prints one summary line and one `SEVERE` line per severe token.

Pass criteria:

- Greedy re-check: **severe ≤ 2** per run, and every `SEVERE` line shows a fluent token in context (for example a different punctuation mark or a synonym).
- Mismatch: about **17–21 per 1k tokens**.
- Needle: **9 / 9**.

If a run has more than 2 severe tokens, or a `SEVERE` line shows a token that does not fit the context, run the re-check two more times with new tags (`flash_check2`, `flash_check3`). The setup fails if the problem repeats.

| Check | Reference result |
| --- | --- |
| Greedy re-check (48 prompts, max 512 tokens each, concurrency 8), 10 runs | mismatch 17.7–20.8 per 1k tokens; severe 0–2 per run (4 in 10 runs) |
| Needle (32K / 64K / 128K × depth 10 / 50 / 90%) | **9 / 9** |

A configuration with a real numerical error (MoE without the swiglu clamp) gives about 20 severe tokens and 33 mismatches per 1k tokens in a single run, and its severe tokens are unrelated to the context.

### 6. Run performance benchmark

```bash
./run_matrix.sh 64 results/flash_matrix.jsonl
```

Defaults reproduce the 36 reference cases:

- Input: **32768 / 65536 / 131072** tokens, including the shared prefix.
- Output: **512 / 1024 / 2048** tokens.
- Target cache: **0 / 30 / 60 / 90%**.
- Concurrency **8**, **64 measured requests**, request rate `inf`.
- Before each case: `/flush_cache`, then 1 warmup request with the same prefix when cache > 0. One excluded warmup round per input length.

Outputs: `results/flash_matrix_summary.md` / `.csv` and one log per case under `logs/`. Cases already present in the result file are skipped, so an interrupted run can be resumed; use a new result file name for a full re-run.

Single case or subset:

```bash
ISLS="32768" OSLS="512" CACHES="0" ./run_matrix.sh 64 results/flash_32k_512_c0.jsonl
```

High-concurrency sweep (cache 0%, concurrency 16 / 32 / 64, 4 × concurrency requests per case; prompts are generated automatically from `.corpus_ids.json`):

```bash
./run_conc_sweep.sh results/flash_conc_sweep.jsonl
```

Output: `results/flash_conc_sweep_summary.md` / `.csv`.

### 7. Run pure prefill / pure decode benchmark

All commands in this section run from `pd_split/`. Results are written to `pd_split/results/`.

| Scenario | Pure prefill (output 1) | Pure decode (cache hit 100%) | Prefill SLO | Decode SLO |
| --- | --- | --- | --- | --- |
| 1 | input 32K / 64K / 128K × cache 0 / 30 / 60 / 90% | input 32K / 64K / 128K × output 512 / 1K / 2K | TTFT mean ≤ 8 s | TTFT mean ≤ 8 s and TPOT mean ≤ 50 ms |
| 2 | input 65536, cache 85% | input 65536, output 800 | TTFT mean ≤ 2 s, P50 ≤ 1.5 s, P90 ≤ 3.5 s, P95 ≤ 4 s, P99 ≤ 4.5 s | TPOT mean ≤ 8.33 ms |
| 3 | input 20480, cache 90% | input 20480, output 350 | TTFT P95 ≤ 7 s | TPOT P95 ≤ 30 ms |

Every scenario runs concurrency 4 / 8 / 16 / 32.

**Pure prefill** — normal server (the server from step 3):

```bash
cd pd_split && mkdir -p logs results
./run_pure_prefill.sh            # scenario 1   -> results/pure_prefill_summary.md
./run_scenarios.sh P             # scenarios 2, 3 -> results/scen1_prefill_summary.md, results/scen2_prefill_summary.md
```

**Pure decode** — stop the normal server first, then start a decode node with the fake transfer backend:

```bash
pkill -f sglang.launch_server; sleep 30
./launch_decode_fake.sh > logs/server_decode_fake.log 2>&1 &
until curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; do sleep 10; done   # wait until this returns
METHOD=fake ./run_pure_decode.sh       # scenario 1   -> results/pure_decode_fake_summary.md
METHOD=fake ./run_scenarios.sh D       # scenarios 2, 3 -> results/scen1_decode_fake_summary.md, results/scen2_decode_fake_summary.md
```

Result file names: `pure_*` = scenario 1, `scen1_*` = scenario 2, `scen2_*` = scenario 3.

`round1_prefill.sh` (pure prefill) and `round2_decode.sh` (pure decode) run the two blocks above end to end, including starting and stopping the server. Example: `setsid nohup ./round1_prefill.sh > logs/round1.log 2>&1 &`. Progress is written to `status.txt`.

### 8. Run DSpark speculative decoding benchmark

The DSpark launcher needs `dspark_config.json` in the model folder. For DeepSeek-V4.1-Flash it is a copy of `config.json`:

```bash
[ -f $MODEL/dspark_config.json ] || cp $MODEL/config.json $MODEL/dspark_config.json
```

Stop any running server, then from `pd_split/`:

```bash
DSPARK=1 ../launch_server_flash.sh > logs/server_dspark.log 2>&1 &
until curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; do sleep 10; done   # wait until this returns
TOKENIZER_MODEL=$MODEL python3 -I ../correctness_check.py flash_dspark   # same pass criteria as section 5
METHOD=warm SUFFIX=_dspark ./run_scenarios.sh D
SUFFIX=_dspark ./run_scenarios.sh P
METHOD=warm ./run_pure_decode.sh results/pure_decode_warm_dspark.jsonl
./run_pure_prefill.sh results/pure_prefill_dspark.jsonl
```

Pure decode uses `METHOD=warm` with DSpark: each case first runs the same prompts with output 16 to fill the radix cache, then runs the measured requests against the cached prompts. `round3_dspark.sh` runs this block end to end.

### 9. Run 2-node PD disaggregation benchmark (Mooncake RDMA + sglang-router)

First complete the generic Mooncake RDMA build and 2-node verification in [mooncake-rdma-setup-guide.md](mooncake-rdma-setup-guide.md) on both nodes (make sure `-DUSE_HIP=ON -DENABLE_MULTI_PROTOCOL=ON` is enabled and `sglang-router` is installed on the router node).

Use `setsid nohup` when launching background processes so they survive terminal/IDE disconnects.

**Node A (`gpu-1`) — Prefill server (TP8, port 30000, bootstrap 8998, all active RDMA NICs):**

```bash
cd /root/workspace/sglang/evaluation && mkdir -p logs results
IB_DEVS=$(rdma link show | awk '/bnxt_re.*state ACTIVE/{sub("/1","",$2); print $2}' | paste -sd,)
echo "Node A ACTIVE IB_DEVS=$IB_DEVS"

setsid nohup env MC_GID_INDEX=3 MOONCAKE_PROTOCOL=rdma HOST=0.0.0.0 \
  ./launch_server_flash.sh \
  --disaggregation-mode prefill \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device "$IB_DEVS" \
  --disaggregation-bootstrap-port 8998 \
  --enable-decoder-swa-bounded-replay \
  </dev/null > logs/server_prefill.log 2>&1 &

until curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; do sleep 5; done && echo "Prefill READY"
```

**Node B (`gpu-20`) — Decode server (TP8, port 30000, all active RDMA NICs):**

```bash
cd /root/workspace/sglang/evaluation && mkdir -p logs results
IB_DEVS=$(rdma link show | awk '/bnxt_re.*state ACTIVE/{sub("/1","",$2); print $2}' | paste -sd,)
echo "Node B ACTIVE IB_DEVS=$IB_DEVS"

setsid nohup env MC_GID_INDEX=3 MOONCAKE_PROTOCOL=rdma HOST=0.0.0.0 \
  ./launch_server_flash.sh \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device "$IB_DEVS" \
  --enable-decoder-swa-bounded-replay \
  </dev/null > logs/server_decode.log 2>&1 &

until curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; do sleep 5; done && echo "Decode READY"
```

> **Important notes on `--enable-decoder-swa-bounded-replay` and RDMA NICs**:
> - On this branch (`3a2925fee`), single-node non-PD serving automatically enables `enable_decoder_swa_bounded_replay=True`, whereas ROCm PD mode defaults it to `False` unless explicitly passed. Omitting `--enable-decoder-swa-bounded-replay` reduces effective prefill throughput by ~45% (`~16k` vs `~29k tok/s`).
> - Use all `ACTIVE` Broadcom Thor2 RDMA ports (e.g. `bnxt_re0,bnxt_re1,bnxt_re2,bnxt_re3,bnxt_re4,bnxt_re5,bnxt_re7,bnxt_re8` on an 8×MI325X node; exclude any `DOWN` ports such as `bnxt_re6`) for uniform traffic striping across all 8 NICs and headroom during bursty high-concurrency KV transfers.

**Node A (`gpu-1`) — Rust PD Router (`sglang-router`, port 8000):**

Wait until both `/health` endpoints return HTTP 200, then start the router in `--pd-disaggregation` mode (do not use `--worker-urls`, which performs regular load balancing without PD bootstrap):

```bash
setsid nohup python3 -m sglang_router.launch_router \
  --pd-disaggregation \
  --prefill http://gpu-1:30000 8998 \
  --decode http://gpu-20:30000 \
  --tokenizer-path /models/DeepSeek-V4.1-Flash/tokenizer.json \
  --host 0.0.0.0 --port 8000 \
  </dev/null > logs/router.log 2>&1 &

until curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null; do sleep 2; done && echo "Router READY"
```

**Accuracy and performance benchmarks via the router (`PORT=8000`):**

`sglang-router` automatically forwards `/flush_cache` to both Prefill and Decode workers, so the existing benchmark scripts work unchanged by setting `PORT=8000` / `URL=http://127.0.0.1:8000`:

```bash
# 1. Needle retrieval (32K / 64K / 128K, pass criteria: 9/9)
URL=http://127.0.0.1:8000 python3 -I needle_check.py pd_flash_needle $MODEL .corpus_ids.json

# 2. Mixed serving: 36-case prefix-cache matrix + 27-case high-concurrency sweep
PORT=8000 MODEL_TITLE="DeepSeek-V4.1-Flash 1P1D (TP8+TP8)" ./run_matrix.sh 64 results/pd_flash_matrix.jsonl
PORT=8000 MODEL_TITLE="DeepSeek-V4.1-Flash 1P1D (TP8+TP8)" ./run_conc_sweep.sh results/pd_flash_conc_sweep.jsonl

# 3. Full unattended 1P1D suite (Pre-flight check + Needle + Matrix + High-Conc + Scenarios 1–3)
#    Set SUFFIX (e.g. SUFFIX=_8nic) to keep results separate from earlier runs; resumable by tag
setsid nohup env SUFFIX=_8nic bash ./run_pd_full.sh </dev/null >> logs/pd_full_bench_8nic.log 2>&1 &
```

> **Note on `correctness_check.py` in PD mode**: `sglang-router` returns `input_token_logprobs` on `/generate` but currently returns an empty list `[]` for `input_top_logprobs`, causing `correctness_check.py`'s rescore step to raise `IndexError`. The 48 generated outputs are still saved to `results/correctness_<tag>_gen.json`, and `severe` tokens (`p < 1%`) can be verified directly from `input_token_logprobs`.

### 10. Prefill validation: TP4 + prefill CP + MegaMoE TP

This section validates prefill performance of a different 8-GPU deployment: two TP4 instances (GPU 0–3 / 4–7, one NUMA node each) behind a router. Each instance:

| Phase | Parallelism |
| --- | --- |
| Prefill | Context parallel (`--enable-prefill-cp --attn-cp-size 4 --cp-strategy interleave`): every rank prefills 1/4 of the new tokens with all 64 heads; KV is all-gathered and every rank keeps the whole KV |
| Decode | Attention TP over heads (`--enable-cp-decode-attn-tp`): every rank holds the whole batch and computes 16 heads |
| MoE | MegaMoE TP (`--moe-a2a-backend megamoe`, `SGLANG_GFX942_MEGA_MOE=tp`): every rank holds all 384 experts at I/4; input all-gather and output reduce-scatter inside the kernel for prefill, a second `ar` instance for decode |
| Prefill rows | `--enable-decoder-swa-bounded-replay`: SGLang enables decoder SWA bounded replay by default only without prefill CP, so with CP it must be passed explicitly. Prefill then computes only the rows the later layers need (prompt-logprob requests still compute every row); not numerically equivalent to full prefill |

Plus this branch's gfx942 switches (block-32 FP8 GEMM configs, BF16 weight cache, wo_a W8A16, sparse-attention head groups) and `--mem-fraction-static 0.89`.

**Sources.** The SGLang MegaMoE integration (`python/sglang/srt/layers/moe/mega_moe_gfx942.py` and its hooks) is merged from `https://github.com/luocheng25/sglang` branch `deepseek_v4.1_mi325` at `2437c456f9`. The kernels are used as is from `https://github.com/luocheng25/aiter` branch `luocheng/mega-tp-v41-tp4` at `30f5a30c5` (M25), imported next to the installed AITER (`/opt/aiter` is unchanged). They need FlyDSL 0.5.3 in the server process; the rest of this guide keeps FlyDSL 0.4.0, so 0.5.3 is installed separately in `/opt/flydsl053`.

**Setup.** The launcher is available on the merged `dsv41-flash-gfx942` branch. It needs SGLang from this branch, rather than the older default `/opt/sglang` commit installed in section 2. From the checkout created there, pin the current merged revision and retain the same override for verification (the `sglang-0001` fix is already present):

```bash
cd /root/workspace/sglang/evaluation
export SGLANG_REPO=https://github.com/bozha1115/sglang.git
export SGLANG_COMMIT="$(git rev-parse HEAD)"
bash setup/setup_env.sh 2>&1 | tee setup_env.log
source /opt/dsv4/env.sh
bash setup/verify_env.sh          # includes the FlyDSL 0.5.3 / M25 checks
```

The isolated M25 tree at `/opt/aiter-megatp-m25` is separate from the newer `/opt/aiter-megatp` + `/opt/venv-megatp` used by `evaluation-megatp/`. To use those newer Flash / Pro launchers instead, follow [their setup guide](../evaluation-megatp/README.md); do not repoint this M25 setup at their AITER tree.

**Launch.** One instance per 4 GPUs; the first start traces every MegaMoE kernel size at load (a few minutes):

```bash
mkdir -p logs
setsid nohup bash /opt/scripts/server_dsv41flash_tp4_cp_megamoe.sh </dev/null > logs/server_c0.log 2>&1 &  # GPU 0-3, :30001
setsid nohup env DEVS=4,5,6,7 NUMA=1 PORT=30002 bash /opt/scripts/server_dsv41flash_tp4_cp_megamoe.sh </dev/null > logs/server_c1.log 2>&1 &  # GPU 4-7, :30002
until curl -sf -m 5 http://127.0.0.1:30001/health >/dev/null && curl -sf -m 5 http://127.0.0.1:30002/health >/dev/null; do sleep 10; done
```

`bash /opt/scripts/server_dsv41flash_tp4_cp_megamoe.sh --help` lists the settings. **Bounded replay is on by default (`BOUNDED_REPLAY=1`); rollback is `BOUNDED_REPLAY=0`**, which drops `--enable-decoder-swa-bounded-replay` for full prefill. `OPT=0` turns this branch's kernel switches off independently; it does not disable bounded replay. Set `MEGATP_AITER_SRC=...` on the launcher too if setup used a nondefault M25 path. If the container has no `numactl`, add `SGLANG_NUMA_BIND_V2=0`. Then start a router on port 30000 with round-robin policy over `http://127.0.0.1:30001` and `http://127.0.0.1:30002`, for example the `sgl-router` binary built from `sgl-router/` (`--policy round_robin --disable-circuit-breaker --retry-max-attempts 1`).

**Benchmark.** Run the accuracy checks of section 5 against each instance (`URL=http://127.0.0.1:30001`, `:30002`). The benchmark scripts of sections 6–7 support two instances: with `WORKER_PORTS="30001 30002"`, cache flushes, shared-prefix warm-up and pure-decode warm-up go to every instance, while measured requests go through the router at `$PORT`. A router without `/health` needs `HEALTH_PATH=/v1/models`. When comparing with instances that run `--attn-dp-size N`, also set `WARM_REPEAT=N` so the shared prefix reaches every DP rank's radix cache. Example (the subset used for validation):

```bash
export PORT=30000 WORKER_PORTS="30001 30002" HEALTH_PATH=/v1/models
ISLS="32768 65536 131072" OSLS="1024" CACHES="0 0.6 0.9" ./run_matrix.sh 64 results/c2x4_matrix.jsonl
ISLS="32768" OSLS="1024" CONCS="16 32 64" ./run_conc_sweep.sh results/c2x4_conc.jsonl
cd pd_split && mkdir -p logs results
ISLS="32768 65536 131072" CACHES="0 0.9" CONCS="4 16" ./run_pure_prefill.sh results/c2x4_prefill_scen1.jsonl
ISLS=65536 CACHES=0.85 CONCS="4 8 16 32" ./run_pure_prefill.sh results/c2x4_prefill_scen2.jsonl
ISLS=20480 CACHES=0.9 CONCS="4 8 16 32" ./run_pure_prefill.sh results/c2x4_prefill_scen3.jsonl
METHOD=warm ISLS=32768 OSLS=1024 CONCS="8 32" ./run_pure_decode.sh results/c2x4_decode_scen1.jsonl
```

**Notes.**

- KV: decode attention TP keeps the whole KV on every rank, so one instance holds about 43M tokens at `--mem-fraction-static 0.89`. Two instances keep separate radix caches; route by prefix if requests share prefixes.
- FlyDSL 0.5.3 traces its kernels into `FLYDSL_RUNTIME_CACHE_DIR` (default `~/.cache/flydsl053`) and also writes `aiter/jit/flydsl_aot/` under `/opt/aiter`.
- First results, one 4-GPU instance against this branch's TP4 + `--attn-dp-size 4` (+ `--enable-dp-lm-head`, bounded replay on by default there) with the same switches, GPU halves swapped over two runs:
  - pure prefill 32K, output 1, cache 0, concurrency 4 / 8: 46.7K / 50.7K -> 74.2K / 74.1K tok/s (+59% / +46%), TTFT 2.78 / 4.83 s -> 1.71 / 3.20 s; without `--enable-decoder-swa-bounded-replay` this deployment gives 48.1K / 48.0K tok/s;
  - warm pure decode 32K/1K, concurrency 4 / 8 (measured without bounded replay): TPOT 11.15 / 12.26 ms -> 7.45 / 9.02 ms (−33% / −26%);
  - greedy re-check 19.0–20.0 mismatches per 1K tokens with 0 severe (with and without bounded replay), needle 9/9.

### 11. Evaluation result reference

Please refer to [dsv4.1-flash-mi325x-performance-1209.md](dsv4.1-flash-mi325x-performance-1209.md).
