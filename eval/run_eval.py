"""Evaluador por capas (memoria, enrutamiento, ejecución) para modos A, B y C."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from asistente.config import Settings
from asistente.engine import AssistantEngine
from asistente.llm import build_llm_client
from asistente.storage import Storage


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def run_evaluation(
    *,
    mode: str,
    backend: str,
    model: str,
    corpus_path: Path,
    base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    cases = json.loads(corpus_path.read_text(encoding="utf-8"))
    enable_direct = mode in {"B", "C"}
    enable_memory = mode in {"A", "C"}

    settings = Settings(
        db_path=":memory:",
        llm_backend=backend,
        llm_base_url=base_url,
        llm_model=model,
    )
    llm = build_llm_client(settings)

    latencies_ms: list[float] = []
    results: list[dict[str, Any]] = []
    by_category: dict[str, dict[str, int]] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, case in enumerate(cases):
            db_file = Path(tmpdir) / f"case_{idx}.db"
            with Storage(str(db_file)) as storage:
                user_id = "eval_user"
                for note in case.get("setup_notes", []):
                    storage.upsert_note(user_id, note["title"], note["body"])
                for pref_text in case.get("setup_preferences", []):
                    storage.add_preference(user_id, pref_text)
                for del_text in case.get("deleted_preferences", []):
                    pref = storage.add_preference(user_id, del_text)
                    storage.delete_preference(user_id, pref["id"], checkpoint=True)

                engine = AssistantEngine(storage=storage, llm=llm, settings=settings)
                t0 = time.perf_counter()
                run = engine.submit_request(
                    user_id=user_id,
                    device_id="eval_runner",
                    client_request_key=f"eval-{case['id']}",
                    text=case["input_text"],
                    enable_direct_route=enable_direct,
                    enable_memory=enable_memory,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)

                # Capa 1: retrieval_ok
                expected_hit = case.get("expected_retrieval_hit")
                forbidden_text = case.get("forbidden_retrieval_text")
                retrieved_hits = storage.search_memory(user_id, case["input_text"], limit=3)
                joined_hits = " ".join(
                    f"{h['title']} {h['text']}" for h in retrieved_hits
                ).lower()

                if not enable_memory:
                    retrieval_ok = expected_hit is None
                else:
                    retrieval_ok = True
                    if expected_hit is not None:
                        retrieval_ok = expected_hit.lower() in joined_hits
                    if forbidden_text and forbidden_text.lower() in joined_hits:
                        retrieval_ok = False

                # Capa 2: routing_and_args_ok
                ctx = run.get("context_snapshot") or {}
                actual_route = ctx.get("route")
                actual_skill = ctx.get("skill")
                if mode == "A":
                    routing_ok = actual_route == "llm"
                else:
                    routing_ok = (
                        actual_route == case["expected_route"]
                        and actual_skill == case["expected_skill"]
                    )

                # Capa 3: execution_state_ok
                if mode == "A":
                    execution_ok = run["state"] == "completed"
                else:
                    execution_ok = run["state"] == case["expected_state"]

                cat = case["category"]
                bucket = by_category.setdefault(
                    cat,
                    {
                        "total": 0,
                        "retrieval_ok": 0,
                        "routing_ok": 0,
                        "execution_ok": 0,
                        "all_ok": 0,
                    },
                )
                bucket["total"] += 1
                bucket["retrieval_ok"] += int(retrieval_ok)
                bucket["routing_ok"] += int(routing_ok)
                bucket["execution_ok"] += int(execution_ok)
                bucket["all_ok"] += int(retrieval_ok and routing_ok and execution_ok)

                results.append(
                    {
                        "id": case["id"],
                        "category": cat,
                        "latency_ms": round(elapsed_ms, 3),
                        "retrieval_ok": retrieval_ok,
                        "routing_and_args_ok": routing_ok,
                        "execution_state_ok": execution_ok,
                        "actual_route": actual_route,
                        "actual_skill": actual_skill,
                        "actual_state": run["state"],
                    }
                )

    total = len(results)
    summary = {
        "mode": mode,
        "backend": backend,
        "model": model,
        "total_cases": total,
        "retrieval_ok": f"{sum(r['retrieval_ok'] for r in results)}/{total}",
        "routing_and_args_ok": f"{sum(r['routing_and_args_ok'] for r in results)}/{total}",
        "execution_state_ok": f"{sum(r['execution_state_ok'] for r in results)}/{total}",
        "latency_p50_ms": round(statistics.median(latencies_ms), 3) if latencies_ms else 0.0,
        "latency_p95_ms": round(_percentile(latencies_ms, 95.0), 3) if latencies_ms else 0.0,
        "by_category": {
            cat: {
                "retrieval_ok": f"{vals['retrieval_ok']}/{vals['total']}",
                "routing_and_args_ok": f"{vals['routing_ok']}/{vals['total']}",
                "execution_state_ok": f"{vals['execution_ok']}/{vals['total']}",
                "all_ok": f"{vals['all_ok']}/{vals['total']}",
            }
            for cat, vals in by_category.items()
        },
        "cases": results,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluador por capas del corpus español.")
    parser.add_argument("--mode", choices=["A", "B", "C"], default="C")
    parser.add_argument("--backend", choices=["mock", "ollama", "openai_compat"], default="mock")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=ROOT_DIR / "eval" / "corpus_es.json",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = run_evaluation(
        mode=args.mode,
        backend=args.backend,
        model=args.model,
        corpus_path=args.corpus,
        base_url=args.base_url,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    printable = {k: v for k, v in report.items() if k != "cases"}
    print(json.dumps(printable, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

