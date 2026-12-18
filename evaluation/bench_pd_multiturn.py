#!/usr/bin/env python3
"""真实多轮对话（Closed-Loop Multi-Turn）PD 分离 A/B 压测脚本（适用于 MoRI 与 Mooncake）。

特点：
  1. 真实闭环多轮：每个 Session 维护独立对话历史，将上一轮模型真实输出的 assistant 文本
     拼接进下一轮输入，按会话顺序逐轮递增上下文长度。
  2. 严格可复现 A/B 对比：复用 evaluation/.corpus_ids.json + 固定 seed 生成自然文本，
     默认 temperature=0 + ignore_eos=True，避免两端输出长度漂移导致对比失真。
  3. 完整流式指标：通过 SSE (stream=True) 精确采集整体与分轮次 (Round 1..R) 的
     TTFT Mean/P50/P90/P99、TPOT Mean/P90、Output/Total 吞吐及缓存命中率。
  4. 输出 JSONL 兼容 compare_pd_backends.py，并支持 --compare-base 直接输出对比表
     （基线文件不存在时自动跳过并正常退出）。

用法：
  # MoRI 侧运行（默认 128 会话 x 8 轮，最大并发 64，预计约 5~8 分钟）：
  python3 bench_pd_multiturn.py --port 8000 --backend-tag mori_8nic_replay

  # Mooncake 侧运行（自动与 MoRI 或指定基线对比）：
  python3 bench_pd_multiturn.py --port 8000 --backend-tag mooncake_8nic_replay \
    --compare-base results/pd_mori_8nic_replay_multiturn.jsonl --base-name MoRI-8NIC
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional

import aiohttp
from tokenizers import Tokenizer


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def build_turn_prompts(
    corpus_path: Path,
    tokenizer_path: Path,
    num_sessions: int,
    num_rounds: int,
    turn_tokens: int,
    seed: int,
) -> List[List[str]]:
    tok = Tokenizer.from_file(str(tokenizer_path))
    ids: List[int] = json.loads(corpus_path.read_text(encoding="utf-8"))
    if len(ids) <= turn_tokens + 16:
        raise ValueError(f"Corpus too short ({len(ids)} tokens) for turn_tokens={turn_tokens}")

    rng = random.Random(seed)
    max_start = len(ids) - turn_tokens - 1
    sessions: List[List[str]] = []
    for s_idx in range(num_sessions):
        turns: List[str] = []
        for r_idx in range(num_rounds):
            start = rng.randint(0, max_start)
            chunk = tok.decode(ids[start : start + turn_tokens], skip_special_tokens=True)
            turns.append(f"[Session {s_idx} Round {r_idx + 1}] Summarize and continue based on context:\n{chunk}")
        sessions.append(turns)
    return sessions


async def send_chat_turn(
    http: aiohttp.ClientSession,
    url: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    ignore_eos: bool,
    timeout_s: float,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": ignore_eos,
    }
    t_start = time.perf_counter()
    t_first: Optional[float] = None
    prev_t: Optional[float] = None
    itls_ms: List[float] = []
    content_parts: List[str] = []
    usage: dict = {}
    streamed_chunks = 0

    try:
        async with http.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            if resp.status != 200:
                err = await resp.text()
                return {"ok": False, "error": f"HTTP {resp.status}: {err[:300]}"}

            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    elif prev_t is not None:
                        itls_ms.append((now - prev_t) * 1000.0)
                    prev_t = now
                    content_parts.append(piece)
                    streamed_chunks += 1
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    t_end = time.perf_counter()
    if t_first is None:
        return {"ok": False, "error": "empty stream response"}

    ttft_ms = (t_first - t_start) * 1000.0
    e2e_ms = (t_end - t_start) * 1000.0
    comp_tokens = int(usage.get("completion_tokens") or max(1, streamed_chunks))
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    ptd = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(ptd.get("cached_tokens") or 0)
    tpot_ms = (e2e_ms - ttft_ms) / max(1, comp_tokens - 1) if comp_tokens > 1 else 0.0

    return {
        "ok": True,
        "reply": "".join(content_parts),
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
        "tpot_ms": tpot_ms,
        "itls_ms": itls_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "cached_tokens": cached_tokens,
    }


async def run_session(
    s_idx: int,
    prompts: List[str],
    sem: asyncio.Semaphore,
    http: aiohttp.ClientSession,
    url: str,
    model: str,
    max_tokens: int,
    ignore_eos: bool,
    mean_think_sec: float,
    seed: int,
    timeout_s: float,
) -> List[dict]:
    rng = random.Random(seed * 100003 + s_idx)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": "You are a concise technical assistant."}
    ]
    records: List[dict] = []

    # 错开初始会话启动，避免所有客户端完全在同一微秒打到第 1 轮
    if mean_think_sec > 0:
        await asyncio.sleep(rng.uniform(0.0, min(mean_think_sec, 1.0)))

    for r_idx, user_text in enumerate(prompts, start=1):
        messages.append({"role": "user", "content": user_text})
        async with sem:
            res = await send_chat_turn(http, url, model, messages, max_tokens, ignore_eos, timeout_s)
        res["session"] = s_idx
        res["round"] = r_idx
        records.append(res)
        if not res["ok"]:
            break
        # 真实多轮：将上一轮模型输出拼接进对话历史
        messages.append({"role": "assistant", "content": res["reply"]})
        if r_idx < len(prompts) and mean_think_sec > 0:
            await asyncio.sleep(rng.expovariate(1.0 / mean_think_sec))

    return records


def summarize_group(tag: str, items: List[dict], duration_s: float, max_conc: int) -> dict:
    ok_items = [x for x in items if x.get("ok")]
    ttfts = [x["ttft_ms"] for x in ok_items]
    tpots = [x["tpot_ms"] for x in ok_items if x["tpot_ms"] > 0]
    e2es = [x["e2e_ms"] for x in ok_items]
    itls = [v for x in ok_items for v in x["itls_ms"]]
    total_in = sum(x["prompt_tokens"] for x in ok_items)
    total_out = sum(x["completion_tokens"] for x in ok_items)
    total_cached = sum(x["cached_tokens"] for x in ok_items)
    hit_pct = (total_cached / total_in * 100.0) if total_in > 0 else 0.0

    return {
        "tag": tag,
        "completed": len(ok_items),
        "failed": len(items) - len(ok_items),
        "max_concurrency": max_conc,
        "duration": duration_s,
        "request_throughput": len(ok_items) / duration_s if duration_s > 0 else 0.0,
        "output_throughput": total_out / duration_s if duration_s > 0 else 0.0,
        "total_throughput": (total_in + total_out) / duration_s if duration_s > 0 else 0.0,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "mean_ttft_ms": statistics.mean(ttfts) if ttfts else 0.0,
        "median_ttft_ms": percentile(ttfts, 50),
        "p90_ttft_ms": percentile(ttfts, 90),
        "p95_ttft_ms": percentile(ttfts, 95),
        "p99_ttft_ms": percentile(ttfts, 99),
        "mean_tpot_ms": statistics.mean(tpots) if tpots else 0.0,
        "median_tpot_ms": percentile(tpots, 50),
        "p90_tpot_ms": percentile(tpots, 90),
        "p99_tpot_ms": percentile(tpots, 99),
        "mean_itl_ms": statistics.mean(itls) if itls else 0.0,
        "p99_itl_ms": percentile(itls, 99),
        "mean_e2e_latency_ms": statistics.mean(e2es) if e2es else 0.0,
        "cache_report": {
            "total_prompt_tokens": total_in,
            "total_cached_tokens": total_cached,
            "cache_hit_rate_pct": hit_pct,
        },
    }


def pct_delta(base_v: float, cand_v: float) -> str:
    if base_v == 0:
        return "N/A"
    return f"{(cand_v - base_v) / base_v * 100.0:+.2f}%"


def write_comparison(base_path: Path, cand_path: Path, base_name: str, cand_name: str, out_prefix: Path) -> None:
    if not base_path.is_file():
        print(f"[SKIP] Baseline file not found: {base_path} (nothing to compare).")
        return
    base_map = {json.loads(l)["tag"]: json.loads(l) for l in base_path.read_text().splitlines() if l.strip()}
    cand_map = {json.loads(l)["tag"]: json.loads(l) for l in cand_path.read_text().splitlines() if l.strip()}
    tags = [t for t in cand_map if t in base_map]
    if not tags:
        print(f"[SKIP] No overlapping tags between {base_path} and {cand_path}.")
        return

    headers = [
        "Tag",
        f"TTFT Mean {base_name}(ms)",
        f"TTFT Mean {cand_name}(ms)",
        "TTFT Mean Δ",
        f"TTFT P90 {base_name}(ms)",
        f"TTFT P90 {cand_name}(ms)",
        "TTFT P90 Δ",
        f"TTFT P99 {base_name}(ms)",
        f"TTFT P99 {cand_name}(ms)",
        "TTFT P99 Δ",
        f"TPOT Mean {base_name}(ms)",
        f"TPOT Mean {cand_name}(ms)",
        "TPOT Mean Δ",
        f"Out tok/s {base_name}",
        f"Out tok/s {cand_name}",
        "Out tok/s Δ",
        f"Completed ({base_name}/{cand_name})",
    ]
    rows = []
    for t in tags:
        b, c = base_map[t], cand_map[t]
        rows.append([
            t,
            f"{b['mean_ttft_ms']:.1f}", f"{c['mean_ttft_ms']:.1f}", pct_delta(b["mean_ttft_ms"], c["mean_ttft_ms"]),
            f"{b['p90_ttft_ms']:.1f}", f"{c['p90_ttft_ms']:.1f}", pct_delta(b["p90_ttft_ms"], c["p90_ttft_ms"]),
            f"{b['p99_ttft_ms']:.1f}", f"{c['p99_ttft_ms']:.1f}", pct_delta(b["p99_ttft_ms"], c["p99_ttft_ms"]),
            f"{b['mean_tpot_ms']:.2f}", f"{c['mean_tpot_ms']:.2f}", pct_delta(b["mean_tpot_ms"], c["mean_tpot_ms"]),
            f"{b['output_throughput']:.2f}", f"{c['output_throughput']:.2f}", pct_delta(b["output_throughput"], c["output_throughput"]),
            f"{b['completed']}/{c['completed']}",
        ])

    md = [
        f"# 真实多轮对话 PD 对比：{base_name} vs {cand_name}\n",
        f"- Baseline: `{base_path}` | Candidate: `{cand_path}`\n",
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
        *["| " + " | ".join(r) + " |" for r in rows],
    ]
    text = "\n".join(md) + "\n"
    print("\n" + text)
    Path(f"{out_prefix}.md").write_text(text, encoding="utf-8")
    with Path(f"{out_prefix}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    print(f"Saved comparison: {out_prefix}.md / .csv")


PRESETS = {
    "light": dict(num_sessions=64, num_rounds=6, max_concurrency=32, turn_input_tokens=512, max_output_tokens=128),
    "standard": dict(num_sessions=128, num_rounds=8, max_concurrency=64, turn_input_tokens=1024, max_output_tokens=256),
    "stress": dict(num_sessions=256, num_rounds=10, max_concurrency=128, turn_input_tokens=1024, max_output_tokens=256),
}


async def run_one_config(
    args: argparse.Namespace,
    cfg: dict,
    eval_dir: Path,
    corpus_path: Path,
    tok_path: Path,
    url_base: str,
    chat_url: str,
) -> List[dict]:
    ns, nr, mc = cfg["num_sessions"], cfg["num_rounds"], cfg["max_concurrency"]
    tin, mout = cfg["turn_input_tokens"], cfg["max_output_tokens"]
    print(f"\n[multiturn] Running tier: sessions={ns}, rounds={nr}, conc={mc}, "
          f"turn_tokens={tin}, max_out={mout}, seed={args.seed}")
    session_prompts = build_turn_prompts(corpus_path, tok_path, ns, nr, tin, args.seed)

    connector = aiohttp.TCPConnector(limit=max(mc * 2, 256))
    async with aiohttp.ClientSession(connector=connector) as http:
        async with http.get(f"{url_base}/health", timeout=aiohttp.ClientTimeout(total=10)) as r:
            if r.status != 200:
                raise SystemExit(f"Server {url_base} not healthy (HTTP {r.status})")

        if args.flush_before:
            async with http.post(f"{url_base}/flush_cache", timeout=aiohttp.ClientTimeout(total=60)) as _:
                pass
            await asyncio.sleep(2.0)

        sem = asyncio.Semaphore(mc)
        t0 = time.perf_counter()
        tasks = [
            asyncio.create_task(
                run_session(
                    s_idx=i,
                    prompts=session_prompts[i],
                    sem=sem,
                    http=http,
                    url=chat_url,
                    model=args.model,
                    max_tokens=mout,
                    ignore_eos=not args.allow_eos,
                    mean_think_sec=args.mean_think_sec,
                    seed=args.seed,
                    timeout_s=args.timeout,
                )
            )
            for i in range(ns)
        ]
        all_session_results = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t0

    flat = [item for sess in all_session_results for item in sess]
    prefix = f"multiturn;s={ns};r={nr};c={mc};in={tin};out={mout}"
    summaries = [summarize_group(f"{prefix};round=all", flat, wall_s, mc)]
    for r_idx in range(1, nr + 1):
        r_items = [x for x in flat if x["round"] == r_idx]
        summaries.append(summarize_group(f"{prefix};round={r_idx}", r_items, wall_s, mc))

    print(f"=== Multi-Turn Summary ({args.backend_tag} | s={ns} r={nr} c={mc}) | wall={wall_s:.1f}s ===")
    print("| Round | Completed | Failed | Avg In Tok | TTFT Mean(ms) | TTFT P90(ms) | TTFT P99(ms) | TPOT Mean(ms) | Out tok/s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for s in summaries:
        r_label = s["tag"].split("round=")[-1]
        avg_in = s["total_input_tokens"] / max(1, s["completed"])
        print(
            f"| {r_label} | {s['completed']} | {s['failed']} | {avg_in:.0f} | "
            f"{s['mean_ttft_ms']:.1f} | {s['p90_ttft_ms']:.1f} | {s['p99_ttft_ms']:.1f} | "
            f"{s['mean_tpot_ms']:.2f} | {s['output_throughput']:.2f} |"
        )
    return summaries


async def run_benchmark(args: argparse.Namespace) -> None:
    eval_dir = Path(__file__).resolve().parent
    corpus_path = Path(args.corpus) if args.corpus else eval_dir / ".corpus_ids.json"
    tok_path = Path(args.model) / "tokenizer.json"
    out_jsonl = Path(args.output) if args.output else eval_dir / "results" / f"pd_{args.backend_tag}_multiturn.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    url_base = f"http://127.0.0.1:{args.port}"
    chat_url = f"{url_base}/v1/chat/completions"

    if args.preset == "all":
        configs = [PRESETS["light"], PRESETS["standard"], PRESETS["stress"]]
    elif args.preset in PRESETS:
        configs = [PRESETS[args.preset]]
    else:
        configs = [dict(
            num_sessions=args.num_sessions,
            num_rounds=args.num_rounds,
            max_concurrency=args.max_concurrency,
            turn_input_tokens=args.turn_input_tokens,
            max_output_tokens=args.max_output_tokens,
        )]

    mode = "a" if args.append else "w"
    with out_jsonl.open(mode, encoding="utf-8") as f:
        for cfg in configs:
            summaries = await run_one_config(args, cfg, eval_dir, corpus_path, tok_path, url_base, chat_url)
            for row in summaries:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    print(f"\nSaved -> {out_jsonl}")

    if args.compare_base:
        cmp_out = (
            Path(args.compare_out)
            if args.compare_out
            else eval_dir / "results" / f"compare_multiturn_{args.base_name}_vs_{args.backend_tag}"
        )
        write_comparison(Path(args.compare_base), out_jsonl, args.base_name, args.backend_tag, cmp_out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Closed-loop multi-turn PD disaggregation benchmark.")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", default="/models/DeepSeek-V4.1-Flash")
    p.add_argument("--corpus", default=None, help="Path to .corpus_ids.json")
    p.add_argument("--backend-tag", default="mori_8nic_replay")
    p.add_argument("--preset", choices=["custom", "light", "standard", "stress", "all"], default="custom",
                   help="Preset tier(s): light (64x6), standard (128x8), stress (256x10), or all")
    p.add_argument("--num-sessions", type=int, default=128)
    p.add_argument("--num-rounds", type=int, default=8)
    p.add_argument("--max-concurrency", type=int, default=64)
    p.add_argument("--turn-input-tokens", type=int, default=1024)
    p.add_argument("--max-output-tokens", type=int, default=256)
    p.add_argument("--mean-think-sec", type=float, default=1.0, help="Mean exponential think time between turns")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--allow-eos", action="store_true", help="Do not set ignore_eos=True")
    p.add_argument("--no-flush", dest="flush_before", action="store_false", default=True)
    p.add_argument("--append", action="store_true", help="Append to output JSONL instead of overwriting")
    p.add_argument("--output", default=None, help="Output JSONL path")
    p.add_argument("--compare-base", default=None, help="Optional baseline JSONL to compare against")
    p.add_argument("--base-name", default="Mooncake")
    p.add_argument("--compare-out", default=None, help="Output prefix for comparison .md/.csv")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(run_benchmark(parse_args()))
