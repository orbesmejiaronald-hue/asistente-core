"""Benchmark reproducible en hardware local (RAM, swap, TTFT p50/p95 y tok/s)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from asistente.llm import OllamaLLMClient


def _read_proc_kv(path: str) -> dict[str, int]:
    data: dict[str, int] = {}
    proc_file = Path(path)
    if not proc_file.is_file():
        return data
    for line in proc_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            key = parts[0].rstrip(":")
            try:
                data[key] = int(parts[1])
            except ValueError:
                continue
    return data


def _snapshot_hw() -> dict[str, int]:
    meminfo = _read_proc_kv("/proc/meminfo")
    vmstat = _read_proc_kv("/proc/vmstat")
    return {
        "mem_available_kib": meminfo.get("MemAvailable", 0),
        "swap_free_kib": meminfo.get("SwapFree", 0),
        "swap_total_kib": meminfo.get("SwapTotal", 0),
        "pswpin": vmstat.get("pswpin", 0),
        "pswpout": vmstat.get("pswpout", 0),
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def run_benchmark(
    *,
    base_url: str,
    model: str,
    runs: int,
    ctx: int,
    threads: int,
) -> dict[str, Any]:
    client = OllamaLLMClient(
        base_url=base_url,
        model=model,
        num_ctx=ctx,
        num_threads=threads,
    )
    prompt = (
        "Resume en tres viñetas breves por qué conviene confirmar antes de borrar "
        "una nota importante en un asistente personal."
    )

    hw_start = _snapshot_hw()
    cold_load_ms = 0.0
    ttft_hot_ms: list[float] = []
    tok_per_sec: list[float] = []
    min_mem_avail_kib = hw_start["mem_available_kib"]

    for i in range(runs + 1):
        before = _snapshot_hw()
        t0 = time.perf_counter()
        resp = client.generate(prompt=prompt)
        total_ms = (time.perf_counter() - t0) * 1000.0
        after = _snapshot_hw()

        min_mem_avail_kib = min(
            min_mem_avail_kib,
            before["mem_available_kib"],
            after["mem_available_kib"],
        )

        approx_ttft_ms = resp.load_ms + resp.prompt_eval_ms
        if approx_ttft_ms <= 0.0:
            approx_ttft_ms = total_ms

        tps = (
            (resp.eval_tokens / (resp.eval_ms / 1000.0))
            if resp.eval_ms > 0.0 and resp.eval_tokens > 0
            else 0.0
        )

        if i == 0:
            cold_load_ms = round(resp.load_ms or total_ms, 2)
        else:
            ttft_hot_ms.append(approx_ttft_ms)
            if tps > 0.0:
                tok_per_sec.append(tps)

    hw_end = _snapshot_hw()
    delta_pswpin = hw_end["pswpin"] - hw_start["pswpin"]
    delta_pswpout = hw_end["pswpout"] - hw_start["pswpout"]
    min_mem_avail_mib = round(min_mem_avail_kib / 1024.0, 1)
    ttft_p50 = round(statistics.median(ttft_hot_ms), 2) if ttft_hot_ms else 0.0
    ttft_p95 = round(_percentile(ttft_hot_ms, 95.0), 2) if ttft_hot_ms else 0.0
    tps_p50 = round(statistics.median(tok_per_sec), 2) if tok_per_sec else 0.0

    passed = (
        min_mem_avail_mib >= 1024.0
        and delta_pswpin == 0
        and delta_pswpout == 0
        and ttft_p95 <= 5000.0
    )

    return {
        "model": model,
        "num_ctx": ctx,
        "num_threads": threads,
        "hot_runs": runs,
        "cold_load_ms": cold_load_ms,
        "ttft_hot_p50_ms": ttft_p50,
        "ttft_hot_p95_ms": ttft_p95,
        "tok_s_p50": tps_p50,
        "min_mem_available_mib": min_mem_avail_mib,
        "delta_pswpin": delta_pswpin,
        "delta_pswpout": delta_pswpout,
        "verdict_thresholds": {
            "mem_available_ge_1024_mib": min_mem_avail_mib >= 1024.0,
            "zero_swap_io": delta_pswpin == 0 and delta_pswpout == 0,
            "ttft_p95_le_5000_ms": ttft_p95 <= 5000.0,
            "overall_pass": passed,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark local de CPU/RAM/swap contra Ollama."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    report = run_benchmark(
        base_url=args.base_url,
        model=args.model,
        runs=args.runs,
        ctx=args.ctx,
        threads=args.threads,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

