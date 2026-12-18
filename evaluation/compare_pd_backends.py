#!/usr/bin/env python3
"""对比两份 SGLang PD 分离压测 JSONL 结果（例如 Mooncake vs MoRI），按 tag 对齐输出 Markdown 与 CSV。

用法:
  python3 compare_pd_backends.py \
    --base results/pd_flash_matrix.jsonl --base-name Mooncake \
    --cand results/pd_mori_matrix_sample.jsonl --cand-name MoRI \
    --out results/compare_matrix_mooncake_vs_mori
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Tuple


def load_jsonl(path: Path) -> Dict[str, dict]:
    records: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            tag = r.get("tag")
            if tag:
                records[tag] = r
    return records


def parse_tag(tag: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in tag.split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def sort_key(tag: str) -> Tuple[int, int, int, float, str]:
    kv = parse_tag(tag)
    return (
        int(kv.get("conc", 8)),
        int(kv.get("isl", 0)),
        int(kv.get("osl", 0)),
        float(kv.get("cache", 0.0)),
        tag,
    )


def fmt_len(n: int) -> str:
    return f"{n // 1024}K" if n >= 1024 and n % 1024 == 0 else str(n)


def fmt_case(tag: str) -> str:
    kv = parse_tag(tag)
    if "isl" in kv and "osl" in kv:
        isl = fmt_len(int(kv["isl"]))
        osl = fmt_len(int(kv["osl"]))
        cache = f"{float(kv.get('cache', 0)) * 100:.0f}%"
        conc = kv.get("conc", "8")
        label = f"C{conc} {isl}/{osl} c={cache}"
        if "note" in kv:
            label += f" ({kv['note']})"
        return label
    return tag


def pct_delta(base_val: float, cand_val: float) -> str:
    if base_val == 0:
        return "N/A"
    delta = (cand_val - base_val) / base_val * 100.0
    return f"{delta:+.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two PD benchmark JSONL files by tag.")
    parser.add_argument("--base", required=True, type=Path, help="Baseline JSONL (e.g. Mooncake)")
    parser.add_argument("--cand", required=True, type=Path, help="Candidate JSONL (e.g. MoRI)")
    parser.add_argument("--base-name", default="Mooncake")
    parser.add_argument("--cand-name", default="MoRI")
    parser.add_argument("--out", type=Path, default=None, help="Output prefix (writes .md and .csv)")
    args = parser.parse_args()

    if not args.base.is_file():
        print(f"[SKIP] Baseline file not found: {args.base} (nothing to compare).")
        return
    if not args.cand.is_file():
        print(f"[SKIP] Candidate file not found: {args.cand} (nothing to compare).")
        return

    base_map = load_jsonl(args.base)
    cand_map = load_jsonl(args.cand)
    common_tags = sorted(set(base_map) & set(cand_map), key=sort_key)

    if not common_tags:
        print(
            f"[SKIP] No overlapping tags between {args.base} ({len(base_map)} tags) "
            f"and {args.cand} ({len(cand_map)} tags)."
        )
        return

    bname, cname = args.base_name, args.cand_name
    headers = [
        "Case",
        f"TTFT Mean {bname}(s)",
        f"TTFT Mean {cname}(s)",
        "TTFT Mean Δ",
        f"TTFT P90 {bname}(s)",
        f"TTFT P90 {cname}(s)",
        "TTFT P90 Δ",
        f"TPOT Mean {bname}(ms)",
        f"TPOT Mean {cname}(ms)",
        "TPOT Mean Δ",
        f"TPOT P90 {bname}(ms)",
        f"TPOT P90 {cname}(ms)",
        "TPOT P90 Δ",
        f"Out tok/s {bname}",
        f"Out tok/s {cname}",
        "Out tok/s Δ",
        f"Total tok/s {bname}",
        f"Total tok/s {cname}",
        "Total tok/s Δ",
        f"Completed ({bname}/{cname})",
    ]

    rows = []
    for tag in common_tags:
        b = base_map[tag]
        c = cand_map[tag]
        rows.append(
            [
                fmt_case(tag),
                f"{b['mean_ttft_ms'] / 1000:.3f}",
                f"{c['mean_ttft_ms'] / 1000:.3f}",
                pct_delta(b["mean_ttft_ms"], c["mean_ttft_ms"]),
                f"{b['p90_ttft_ms'] / 1000:.3f}",
                f"{c['p90_ttft_ms'] / 1000:.3f}",
                pct_delta(b["p90_ttft_ms"], c["p90_ttft_ms"]),
                f"{b['mean_tpot_ms']:.2f}",
                f"{c['mean_tpot_ms']:.2f}",
                pct_delta(b["mean_tpot_ms"], c["mean_tpot_ms"]),
                f"{b['p90_tpot_ms']:.2f}",
                f"{c['p90_tpot_ms']:.2f}",
                pct_delta(b["p90_tpot_ms"], c["p90_tpot_ms"]),
                f"{b['output_throughput']:.2f}",
                f"{c['output_throughput']:.2f}",
                pct_delta(b["output_throughput"], c["output_throughput"]),
                f"{b['total_throughput']:.2f}",
                f"{c['total_throughput']:.2f}",
                pct_delta(b["total_throughput"], c["total_throughput"]),
                f"{b['completed']}/{c['completed']}",
            ]
        )

    md_lines = [
        f"# PD 传输后端抽样对比：{bname} vs {cname}\n",
        f"- Baseline (`{bname}`): `{args.base}`",
        f"- Candidate (`{cname}`): `{args.cand}`",
        f"- 共同对比 Case 数：{len(rows)}（延迟类 Δ < 0 表示 {cname} 更优；吞吐类 Δ > 0 表示 {cname} 更优）\n",
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
    ]
    md_lines.extend("| " + " | ".join(r) + " |" for r in rows)
    md_text = "\n".join(md_lines) + "\n"
    print(md_text)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        md_path = Path(f"{args.out}.md")
        csv_path = Path(f"{args.out}.csv")
        md_path.write_text(md_text, encoding="utf-8")
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)
        print(f"Saved: {md_path} and {csv_path}")


if __name__ == "__main__":
    main()
