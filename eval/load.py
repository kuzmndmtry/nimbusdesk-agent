"""Нагрузочное измерение: параллелизм 1/4/8, фиксированная смесь запросов, прогрев не учитывается.
Границы измерения: клиентские времена от отправки запроса до первого непустого `text`-события и до терминального события (включают сеть клиент↔приложение,
очередь допуска/слота модели, поиск, инструменты и генерацию; НЕ включают подготовку тестовых данных). Токены/стоимость — из `done.usage` (оценка, если провайдер не сообщил usage).
  python3 -m eval.load --config baseline --levels 1,4,8 --requests 30 --warmup 4"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nimbus.util import pct

from .client import Api
from .run_eval import ROOT, load_env, parse_tokens, read_jsonl


def build_mix(n, seed):
    pool = []
    for f in ("data/cases_dev.jsonl", "data/cases_eval.jsonl"):
        for c in read_jsonl(ROOT / f):
            if c["category"] in ("rag", "tools", "unknown") and len(c["steps"]) == 1 and c["steps"][0]["operation"] == "message":
                pool.append((c["steps"][0]["user_id"], c["steps"][0]["text"], c["category"]))
    rnd = random.Random(seed)
    rnd.shuffle(pool)
    return [pool[i % len(pool)] for i in range(n)], len(pool)


def one(api, item):
    user, text, cat = item
    r = api.chat(user, text)
    term = [d for e, d in r["events"] if e in ("done", "error")]
    t = term[-1] if term else {}
    ans = "".join(d["delta"] for e, d in r["events"] if e == "text")
    return {"user": user, "category": cat, "http_status": r["status"], "http_error": r["http_error"], "state": t.get("state", "no_terminal_event" if r["status"] == 200 else f"http_{r['status']}"),
            "stop_reason": t.get("stop_reason"), "ttft_ms": r["client_ttft_ms"], "total_ms": r["client_total_ms"], "answer_chars": len(ans), "usage": t.get("usage")}


def level(api, mix, conc):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(conc) as ex:
        rows = list(ex.map(lambda it: one(api, it), mix))
    wall = time.perf_counter() - t0
    ok = [r for r in rows if r["state"] == "completed"]
    errs = {}
    for r in rows:
        if r["state"] != "completed":
            k = r["stop_reason"] or r["state"]
            errs[k] = errs.get(k, 0) + 1
    return rows, {"concurrency": conc, "requests": len(rows), "success": len(ok), "errors": len(rows) - len(ok), "error_kinds": errs,
                  "ttft_p50": pct([r["ttft_ms"] for r in ok], .5), "ttft_p95": pct([r["ttft_ms"] for r in ok], .95),
                  "total_p50": pct([r["total_ms"] for r in ok], .5), "total_p95": pct([r["total_ms"] for r in ok], .95),
                  "rps": len(ok) / wall if wall else None, "wall_s": round(wall, 2),
                  "avg_answer_chars": sum(r["answer_chars"] for r in ok) / len(ok) if ok else None,
                  "tokens_in": sum((r["usage"] or {}).get("input_tokens", 0) for r in rows), "tokens_out": sum((r["usage"] or {}).get("output_tokens", 0) for r in rows),
                  "tokens_estimated_any": any((r["usage"] or {}).get("tokens_estimated") for r in rows), "cost_est": sum((r["usage"] or {}).get("cost_est", 0) or 0 for r in rows)}


def fmt(x, nd=0):
    return "—" if x is None else f"{x:.{nd}f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--levels", default="1,4,8")
    ap.add_argument("--requests", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--out")
    ap.add_argument("--allow-simulator", action="store_true")
    a = ap.parse_args(argv)
    env = load_env()
    run_id = time.strftime("%Y%m%d-%H%M%S")
    api = Api(a.url, parse_tokens(env), f"load-{run_id}", a.config, timeout=180)
    code, h = api.health()
    if h.get("llm", {}).get("backend") == "simulator" and not a.allow_simulator:
        print("ОТКАЗ: LLM_BACKEND=simulator — нагрузочные цифры не отражают GigaChat (--allow-simulator для проверки механики).", file=sys.stderr)
        return 3
    out = Path(a.out or ROOT / "results" / f"load-{run_id}-{a.config}")
    out.mkdir(parents=True, exist_ok=True)
    mix, pool = build_mix(a.requests, a.seed)
    warm, _ = build_mix(a.warmup, a.seed + 1)
    t0 = time.time()
    warm_rows = [one(api, it) for it in warm]  # последовательно, не учитывается
    summaries, all_rows = [], []
    for conc in [int(x) for x in a.levels.split(",")]:
        rows, summ = level(api, mix, conc)
        summaries.append(summ)
        all_rows += [{**r, "concurrency": conc} for r in rows]
        print(f"c={conc}: ok={summ['success']}/{summ['requests']} ttft p50/p95={fmt(summ['ttft_p50'])}/{fmt(summ['ttft_p95'])} total p50/p95={fmt(summ['total_p50'])}/{fmt(summ['total_p95'])} rps={fmt(summ['rps'], 2)}", flush=True)
    meta = {"run_id": run_id, "config": a.config, "config_version": h.get("config_versions", {}).get(a.config), "llm": h.get("llm"), "requests_per_level": a.requests, "warmup": a.warmup,
            "warmup_ok": sum(1 for r in warm_rows if r["state"] == "completed"), "mix_pool_size": pool, "seed": a.seed, "provider_parallel_note": "см. budget.llm_max_parallel в конфигурации",
            "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0))}
    (out / "requests.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({"meta": meta, "levels": summaries}, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["| Параллелизм | Запросы | Успехи | Ошибки | p50/p95 первого текста, мс | p50/p95 полной длительности, мс | Запросов/с |", "|---:|---:|---:|---:|---|---|---:|"]
    for s in summaries:
        md.append(f"| {s['concurrency']} | {s['requests']} | {s['success']} | {s['errors']} {s['error_kinds'] or ''} | {fmt(s['ttft_p50'])} / {fmt(s['ttft_p95'])} | {fmt(s['total_p50'])} / {fmt(s['total_p95'])} | {fmt(s['rps'], 2)} |")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"результаты: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
