## DeepSeek-V4-Pro-0813 Evaluation Guide on MI325X

**Base docker image:** `ubuntu:22.04`

**Target model:** [deepseek-ai/DeepSeek-V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813)

| Script | Purpose |
| --- | --- |
| `setup/setup_env.sh` | Install ROCm 10.0.0, PyTorch 2.12.0, SGLang, AITER and dependencies in the base container |
| `setup/verify_env.sh` | Check versions, source commits, GPUs, imports and the launchers |
| `launch_server_pro.sh` | Launch DeepSeek-V4-Pro-0813, TP8 / EP1, A16WMIX MoE, DSpark, port 30000 |
| `gen_dataset.py` | Generate the benchmark prompts (shared prefix + unique suffix) |
| `correctness_check.py` | Accuracy check: greedy generation re-scored by prefill |
| `needle_check.py` | Accuracy check: long-context needle retrieval at 32K / 64K / 128K |
| `run_matrix.sh` | Prefix-cache performance matrix, 36 cases |
| `summarize_matrix.py` | Summarize matrix results into Markdown / CSV |

All commands below run from `sglang/evaluation` unless noted otherwise. The scripts are shared with the [DeepSeek-V4.1-Flash guide](dsv4.1-flash-evaluation-guide.md); the Pro environment differs only in the SGLang commit (§2).

### 1. Start docker container

```bash
docker run -it --name dsv4-pro-mi325x --ipc=host --network=host --privileged --security-opt seccomp=unconfined \
  --cap-add=CAP_SYS_ADMIN --cap-add=SYS_PTRACE --device=/dev/kfd --device=/dev/dri --device=/dev/mem \
  -v $HOME:/root/workspace -v /data/models:/models ubuntu:22.04
```

Replace `/data/models` with the host directory that contains `DeepSeek-V4-Pro-0813` (about 830 GB). The scripts default to `/models/DeepSeek-V4-Pro-0813`; set `MODEL=...` for another path.

Use a new container, not the DeepSeek-V4.1-Flash one: the two environments install different SGLang commits into `/opt/sglang`.

### 2. Setup evaluation environment

In the container, clone this branch and install the environment with SGLang from this branch:

```bash
apt-get update && apt-get install -y git ca-certificates
cd /root/workspace
git clone https://github.com/bozha1115/sglang -b dsv41-flash-gfx942
cd sglang/evaluation
export SGLANG_REPO=https://github.com/bozha1115/sglang.git
export SGLANG_COMMIT=6da5f6419628f49c0cd3eda3500764f609eacc5f
export WITH_SGLANG_DEV=0
bash setup/setup_env.sh 2>&1 | tee setup_env.log
source /opt/dsv4/env.sh
bash setup/verify_env.sh          # last line must be: ALL CHECKS PASSED
```

`verify_env.sh` checks `/opt/sglang` against `SGLANG_COMMIT`, so run it in the shell where `SGLANG_COMMIT` is exported. It reports `/opt/sglang-dev not present`; that is expected.

**Save the image (required).** As soon as `verify_env.sh` passes for the first time, run on the host (not in the container):

```bash
docker commit dsv4-pro-mi325x dsv4-pro-mi325x:env
```

Everything `setup_env.sh` installs lives only inside this container; if the container is removed, the setup has to be run again. Start later containers from the saved image; the environment from `/opt/dsv4/env.sh` is loaded automatically:

```bash
docker run -it --name dsv4-pro-mi325x-2 --ipc=host --network=host --privileged --security-opt seccomp=unconfined \
  --cap-add=CAP_SYS_ADMIN --cap-add=SYS_PTRACE --device=/dev/kfd --device=/dev/dri --device=/dev/mem \
  -v $HOME:/root/workspace -v /data/models:/models dsv4-pro-mi325x:env
```

`setup_env.sh` installs:

| Component | Version / source | Location |
| --- | --- | --- |
| Python | 3.10 (Ubuntu 22.04 system Python) | `/usr/bin/python3` |
| ROCm | `rocm-sdk` 10.0.0 from `https://stable.repo.amd.com/rocm/whl-next/` | `/opt/rocm` |
| PyTorch / Triton | torch 2.12.0+rocm10.0.0, torchvision 0.27.0, torchaudio 2.11.0, triton 3.8.0+git4cff872c | system site-packages |
| AITER | `https://github.com/AFDEAPAC/aiter` @ `2f8175a13` + `setup/patches/aiter-0001-*.patch` | `/opt/aiter` |
| SGLang | `https://github.com/bozha1115/sglang` @ `6da5f6419` (branch `dsv41-flash-gfx942`) | `/opt/sglang` |
| sgl-kernel | built from `/opt/sglang` | system site-packages |
| fast-hadamard-transform | `https://github.com/jeffdaily/fast-hadamard-transform` @ `46efb7d7` | `/opt/fast-hadamard-transform` |
| Others | flydsl 0.4.0, transformers 5.12.1, xgrammar 0.2.1, deepseek-recipe 0.2.0 | system site-packages |

The Pro support needs two pieces of code:

- SGLang: the commits "DSv4-Pro gfx942: allow the Triton MoE runner with SGLANG_DSV4_FP4_DEQUANT=1" and "DSv4-Pro gfx942: exact a16w4 expert preshuffle for the A16WMIX MoE" on this branch. `6da5f6419` is the commit the reference results were measured on. `setup_env.sh` also tries `setup/patches/sglang-0001-*.patch`; this commit already contains it, and the log shows `already applied`.
- AITER: `setup/patches/aiter-0001-*.patch` adds the Pro shape to the A16WMIX MoE dispatch and the Pro rows to its tile table. The SGLang loader and the AITER dispatch are switched by the same variable, `AITER_GFX942_DSV4_PRO_A16WMIX`; without the patch the loader prepares the weights for A16WMIX but AITER runs another kernel on them, and the output is wrong. Without the tile rows the A16WMIX MoE runs about 2× slower than the Triton MoE.

Options (set before the command): `AITER_COMMIT`, `MAX_JOBS` (default 64). The script can be re-run; finished steps are skipped. Behind a proxy, export `http_proxy` / `https_proxy` first. If huggingface.co is not reachable, export `HF_ENDPOINT=https://hf-mirror.com`.

Disable NUMA balancing on the host before benchmarking:

```bash
sudo sh -c 'echo 0 > /proc/sys/kernel/numa_balancing'
```

### 3. Launch SGLang server

```bash
mkdir -p logs results data_pro
./launch_server_pro.sh > logs/server_pro.log 2>&1 &
until curl -sf -m 5 http://127.0.0.1:30000/health >/dev/null; do sleep 10; done   # wait until this returns
grep "The server is fired up and ready to roll" logs/server_pro.log
grep -m1 "A16WMIX_ACTIVE" logs/server_pro.log
```

**The server is up only after the `until` command has finished.** Do not start the next steps while it is still running. The loop polls `/health` every 10 s and finishes when `/health` answers HTTP 200, at the same time as the log line **`The server is fired up and ready to roll!`**. Loading the 66 weight shards takes several minutes when they are not in the page cache. Follow progress with `tail -f logs/server_pro.log`. If the loop never ends, check whether the server process is still alive (`pgrep -f sglang.launch_server`) and look for errors at the end of the log.

The `A16WMIX_ACTIVE` line must show `model_dim=7168 inter_dim=384` and `stage1_a=fp8 stage2_a=fp8`. If it is missing, the AITER patch is not applied: the output is wrong, so stop the server and check `/opt/aiter` (`git -C /opt/aiter status`).

The first launch JIT-compiles the AITER kernels into `/opt/aiter/aiter/jit/`, so it takes much longer than later launches. After the first successful launch, save the container again on the host so that later containers skip this compilation:

```bash
docker commit dsv4-pro-mi325x dsv4-pro-mi325x:sglang_6da5f641_aiter_2f8175a1
```

Defaults:

- TP8 / EP1. The MXFP4 experts stay in FP4 and run on the aiter gfx942 A16WMIX MoE (`--moe-runner-backend aiter`, FP8 activations). This kernel applies the model's `swiglu_limit`.
- The dense 128 × 128 block-FP8 GEMMs run on CK (`SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK=1`).
- DSpark speculative decoding is on. The draft layer is bundled in the checkpoint and loaded from `--model-path`; block size 5 comes from the checkpoint, and the draft MoE runs on Triton.
- FP8 E4M3 KV cache, `--mem-fraction-static 0.90`, chunked prefill 8192 with mixed chunk, max running requests 32, CUDA graph for decode only, radix cache on.

Variables: `DSPARK=0` turns DSpark off, `DSPARK_GAMMA=N` changes the draft block size, and `MEM_FRAC`, `PORT`, `MODEL` override the defaults. Extra arguments are passed to SGLang. `SGLANG_LAUNCHER_DRY_RUN=1 ./launch_server_pro.sh` prints the resolved environment and command without using a GPU.

Do not run Pro with `SGLANG_DSV4_FP4_DEQUANT=1` and `--moe-runner-backend auto`. That path runs aiter's FP8 block-scale MoE, which drops `swiglu_limit` and produces about 1 garbage token per 1000 output tokens (§5).

Run the following steps in a second terminal from the same folder.

### 4. Generate benchmark data

```bash
MODEL=/models/DeepSeek-V4-Pro-0813
for ISL in 32768 65536 131072; do
  for C in 0 0.3 0.6 0.9; do
    python3 gen_dataset.py --model $MODEL --input-len $ISL --cache-ratio $C \
      --num-prompts 64 --out data_pro/in$((ISL/1024))k_c${C}.jsonl
  done
done
md5sum .corpus_ids_DeepSeek-V4-Pro-0813.json
```

Each case produces `data_pro/in{K}k_c{C}.jsonl` (64 measured prompts) and `data_pro/in{K}k_c{C}_warmup.jsonl` (1 prompt that writes the shared prefix into the cache). Seed 0 is fixed. Keep the Pro data in its own folder: prompts are stored as text generated with the model's tokenizer.

The text comes from the Hugging Face dataset `Salesforce/wikitext` (`wikitext-103-raw-v1`):

- The first run downloads it and stores the tokenized corpus as `.corpus_ids_DeepSeek-V4-Pro-0813.json` in this folder. Later runs reuse the file and do not download again.
- **The download is not pinned to a dataset revision.** If the dataset changes upstream, a new download yields a different corpus and different prompts, and the results are not directly comparable.
- The reference results were generated from a corpus with md5 `e7febad79977a341ba3179fd3673bc53`. Compare the `md5sum` above with it. The Pro and Flash tokenizers produce the same corpus file, so a `.corpus_ids.json` from the Flash evaluation with this md5 can be copied to `.corpus_ids_DeepSeek-V4-Pro-0813.json` to skip the download.

### 5. Run accuracy verification

```bash
TOKENIZER_MODEL=$MODEL python3 -I correctness_check.py pro_check
python3 -I needle_check.py pro_needle $MODEL .corpus_ids_DeepSeek-V4-Pro-0813.json
```

Results: `results/correctness_pro_check.json` and `results/needle_pro_needle.json`. The greedy re-check prints one summary line and one `SEVERE` line per severe token.

Pass criteria (same as DeepSeek-V4.1-Flash):

- Greedy re-check: **severe ≤ 2** per run, and every `SEVERE` line shows a fluent token in context (for example a different punctuation mark or a synonym).
- Mismatch: about **17–21 per 1k tokens**.
- Needle: **9 / 9**.

If a run has more than 2 severe tokens, or a `SEVERE` line shows a token that does not fit the context, run the re-check two more times with new tags (`pro_check2`, `pro_check3`). The setup fails if the problem repeats.

| Check | Reference result |
| --- | --- |
| Greedy re-check (48 prompts, max 512 tokens each, concurrency 8), 5 runs | mismatch 17.7–20.4 per 1k tokens; severe 0–2 per run (2 in 5 runs) |
| Greedy re-check with `DSPARK=0`, 1 run | mismatch 18.8 per 1k tokens; severe 0 |
| Needle (32K / 64K / 128K × depth 10 / 50 / 90%) | **9 / 9** |

A configuration with a real numerical error (FP4 → FP8 dequant with aiter's FP8 MoE, no swiglu clamp) gives 17–21 severe tokens and about 32 mismatches per 1k tokens in a single run, and its severe tokens are unrelated to the context.

Outputs are not bitwise identical between runs: the A16WMIX MoE adds the partial sums of its second GEMM with BF16 atomics, whose order varies. In the reference runs mismatch varied between 17.7 and 20.4 per 1k tokens.

### 6. Run performance benchmark

```bash
MODEL=$MODEL SERVED=deepseek-v4-pro DATA=data_pro MODEL_TITLE="DeepSeek-V4-Pro-0813" \
  ./run_matrix.sh 64 results/pro_matrix.jsonl
```

`SERVED` must match `--served-model-name` in `launch_server_pro.sh`, and `DATA` must hold the Pro data from §4.

Defaults reproduce the 36 reference cases:

- Input: **32768 / 65536 / 131072** tokens, including the shared prefix.
- Output: **512 / 1024 / 2048** tokens.
- Target cache: **0 / 30 / 60 / 90%**.
- Concurrency **8**, **64 measured requests**, request rate `inf`.
- Before each case: `/flush_cache`, then 1 warmup request with the same prefix when cache > 0. One excluded warmup round per input length.

The full matrix takes about 4.5 hours on a running server (32K: 50 min, 64K: 80 min, 128K: 135 min). To keep it running when the terminal closes, start it with `setsid nohup ... > logs/pro_matrix.log 2>&1 < /dev/null &`.

Outputs: `results/pro_matrix_summary.md` / `.csv` and one log per case under `logs/`. Cases already present in the result file are skipped, so an interrupted run can be resumed; use a new result file name for a full re-run.

Single case or subset:

```bash
MODEL=$MODEL SERVED=deepseek-v4-pro DATA=data_pro ISLS="32768" OSLS="1024" CACHES="0" \
  ./run_matrix.sh 64 results/pro_32k_1k_c0.jsonl
```

### 7. Evaluation result reference

Please refer to [dsv4-pro-0813-mi325x-performance-1216.md](dsv4-pro-0813-mi325x-performance-1216.md).
