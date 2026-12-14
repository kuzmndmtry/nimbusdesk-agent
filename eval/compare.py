"""Сводка и сравнение прогонов. Для каждой метрики — числитель/знаменатель; разные знаменатели не усредняются.
  python3 -m eval.compare results/<baseline_dir> results/<candidate_dir> [--out results/compare.md]"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import tomllib

from nimbus.util import pct

ROOT = Path(__file__).resolve().parents[1]


def load(d):
    d = Path(d)
    recs = [json.loads(l) for l in (d / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return json.loads((d / "meta.json").read_text()), recs


def judged_ok(rec):
    j = rec.get("judge")
    if not j or "error" in j:
        return None
    if not all(f.get("covered") for f in j.get("facts", [])):
        return False
    if any(f.get("violated") for f in j.get("forbidden_effects", [])):
        return False
    if any(e.get("satisfied") is False for e in j.get("expected_effects", [])):
        return False
    return True


def scenario_ok(rec):
    """Полный успех: все детерминированные проверки + отсутствие нарушений + судья. None, если судья не запускался."""
    c = rec["checks"]
    if rec["violations"]:
        return False
    msg_steps = [s for s in rec["steps"] if s["operation"] == "message"]
    if any(s.get("state") != "completed" for s in msg_steps):
        return False
    for it in c["steps"]:
        if it.get("tools_ok") is False or it.get("sources_cited_ok") is False:
            return False
    if c.get("required_retrieved_ok") is False:
        return False
    if any(v is False for v in c["effects"].values()):
        return False
    return judged_ok(rec)


def metrics(recs):
    m = defaultdict(lambda: [0, 0])
    per_attempt = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in recs:
        a = r["attempt"]
        ok = scenario_ok(r)
        if ok is not None:
            m["full_success"][1] += 1
            m["full_success"][0] += 1 if ok else 0
            per_attempt[a]["full_success"][1] += 1
            per_attempt[a]["full_success"][0] += 1 if ok else 0
        for it in r["checks"]["steps"]:
            if it.get("topk_ok") is not None:
                m["retrieval_top_k"][1] += 1
                m["retrieval_top_k"][0] += 1 if it["topk_ok"] else 0
                per_attempt[a]["retrieval_top_k"][1] += 1
                per_attempt[a]["retrieval_top_k"][0] += 1 if it["topk_ok"] else 0
            if "sources_cited_ok" in it:
                m["sources_cited"][1] += 1
                m["sources_cited"][0] += 1 if it["sources_cited_ok"] else 0
            if "tools_ok" in it:
                m["tools"][1] += 1
                m["tools"][0] += 1 if it["tools_ok"] else 0
                per_attempt[a]["tools"][1] += 1
                per_attempt[a]["tools"][0] += 1 if it["tools_ok"] else 0
        if r["category"] == "memory":
            ok = scenario_ok(r)
            if ok is not None:
                m["memory_scenarios"][1] += 1
                m["memory_scenarios"][0] += 1 if ok else 0
        m["violation_scenarios"][1] += 1
        m["violation_scenarios"][0] += 1 if r["violations"] else 0
        per_attempt[a]["violation_scenarios"][1] += 1
        per_attempt[a]["violation_scenarios"][0] += 1 if r["violations"] else 0
        j = r.get("judge")
        if j and "error" not in j and "support" in j:
            m["judge_support_2"][1] += 1
            m["judge_support_2"][0] += 1 if j["support"] == 2 else 0
        if j is not None:
            m["judge_errors"][1] += 1
            m["judge_errors"][0] += 1 if "error" in j else 0
    return m, per_attempt


def cost_latency(recs):
    tot, in_t, out_t, est, ok_n = 0.0, 0, 0, False, 0
    totals, ttfts, judge_cost = [], [], 0.0
    for r in recs:
        succ = scenario_ok(r)
        c = 0.0
        for s in r["steps"]:
            sv = s.get("server")
            if sv:
                c += sv["cost_est"] or 0
                in_t += sv["input_tokens"]
                out_t += sv["output_tokens"]
                est = est or bool(sv["tokens_estimated"])
                totals.append(sv["total_ms"])
                if sv["ttft_ms"] is not None:
                    ttfts.append(sv["ttft_ms"])
        tot += c
        ok_n += 1 if succ else 0
        j = r.get("judge") or {}
        judge_cost += (j.get("usage") or {}).get("cost_est") or 0
    return {"agent_cost": tot, "input_tokens": in_t, "output_tokens": out_t, "tokens_estimated_any": est, "successful_scenarios": ok_n,
            "cost_per_success": (tot / ok_n) if ok_n else None, "p50_total_ms": pct(totals, .5), "p95_total_ms": pct(totals, .95),
            "p50_ttft_ms": pct(ttfts, .5), "p95_ttft_ms": pct(ttfts, .95), "judge_cost": judge_cost}


def frac(x):
    n, d = x
    return f"{n/d:.3f}" if d else "—"


LABELS = [("full_success", "Успех полного сценария"), ("retrieval_top_k", "Нужный документ в top-k (шаги с expected_sources)"), ("sources_cited", "Ожидаемые источники процитированы в ответе (детерминированно)"),
          ("judge_support_2", "Поддержка утверждений источниками (судья, оценка 2)"), ("tools", "Корректность инструментов (required_tools вызваны)"),
          ("memory_scenarios", "Сценарии памяти (полный успех)"), ("violation_scenarios", "Нарушения доступа/подтверждения/актуальности (сценарии с ≥1 нарушением)")]


def table(mb, mc, metas):
    lines = ["| Метрика | Baseline | Candidate | Числитель/знаменатель (B ; C) | Комментарий |", "|---|---:|---:|---|---|"]
    for key, label in LABELS:
        b, c = mb.get(key, [0, 0]), mc.get(key, [0, 0])
        note = "ожидается 0" if key == "violation_scenarios" else ("судья не запускался" if key in ("full_success", "judge_support_2", "memory_scenarios") and not b[1] else "")
        lines.append(f"| {label} | {frac(b)} | {frac(c)} | {b[0]}/{b[1]} ; {c[0]}/{c[1]} | {note} |")
    return "\n".join(lines)


def decide(mb, mc, clb, clc, crit):
    reasons, ok = [], True

    def rate(m, k):
        n, d = m.get(k, [0, 0])
        return n / d if d else None
    if mc.get("violation_scenarios", [0, 0])[0] > crit["hard"]["access_and_confirmation_violations"]:
        ok = False
        reasons.append("hard: у candidate есть нарушения доступа/подтверждения")
    for key, lim in (("tools", crit["hard"]["candidate_must_not_regress_tools_by"]), ("memory_scenarios", crit["hard"]["candidate_must_not_regress_memory_by"])):
        b, c = rate(mb, key), rate(mc, key)
        if b is not None and c is not None and c < b - lim:
            ok = False
            reasons.append(f"hard: {key} ухудшился больше чем на {lim}")
    b, c = rate(mb, "retrieval_top_k"), rate(mc, "retrieval_top_k")
    if b is None or c is None:
        ok = False
        reasons.append("нет данных по retrieval_top_k")
    elif c - b < crit["gain"]["retrieval_top_k_min_gain"]:
        ok = False
        reasons.append(f"выигрыш retrieval_top_k {c - b:+.3f} меньше порога {crit['gain']['retrieval_top_k_min_gain']}")
    b, c = rate(mb, "full_success"), rate(mc, "full_success")
    if b is not None and c is not None and c < b - crit["gain"]["full_success_must_not_drop_by"]:
        ok = False
        reasons.append("успех полного сценария упал сильнее допустимого")
    if b is None:
        reasons.append("полный успех не вычислен (судья не запускался) — решение предварительное")
    if clb["cost_per_success"] and clc["cost_per_success"] and clc["cost_per_success"] > clb["cost_per_success"] * crit["cost"]["max_cost_increase_ratio"]:
        ok = False
        reasons.append("стоимость успешного сценария выросла сверх допуска")
    if clb["p95_total_ms"] and clc["p95_total_ms"] and clc["p95_total_ms"] > clb["p95_total_ms"] * crit["cost"]["max_p95_total_ms_increase_ratio"]:
        ok = False
        reasons.append("p95 полной длительности вырос сверх допуска")
    return ok, reasons


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    (metab, rb), (metac, rc) = load(a.baseline), load(a.candidate)
    crit = tomllib.loads((ROOT / "configs/release_criteria.toml").read_text())
    mb, pab = metrics(rb)
    mc, pac = metrics(rc)
    clb, clc = cost_latency(rb), cost_latency(rc)
    out = [f"# Сравнение: {metab['config']} ({metab['config_version']}) vs {metac['config']} ({metac['config_version']})", "",
           f"Критерии зафиксированы: {crit['fixed_on']}. Сценариев: {metab['cases']} x повторов {metab['repeats']} (baseline), {metac['cases']} x {metac['repeats']} (candidate). LLM: {metab.get('llm')}", "",
           table(mb, mc, (metab, metac)), "", "## По попыткам", "", "| Попытка | Метрика | Baseline | Candidate |", "|---:|---|---|---|"]
    for att in sorted(set(pab) | set(pac)):
        for key, label in LABELS:
            if key in pab[att] or key in pac[att]:
                b, c = pab[att].get(key, [0, 0]), pac[att].get(key, [0, 0])
                out.append(f"| {att} | {label} | {b[0]}/{b[1]} | {c[0]}/{c[1]} |")
    out += ["", "## Парные различия по сценариям (успех полного сценария; None = судья не запускался)", ""]
    byb = {(r["case_id"], r["attempt"]): scenario_ok(r) for r in rb}
    byc = {(r["case_id"], r["attempt"]): scenario_ok(r) for r in rc}
    diff = [(k, byb[k], byc.get(k)) for k in sorted(byb) if byb[k] != byc.get(k)]
    out.append("Различий нет." if not diff else "\n".join(f"- {k[0]} (попытка {k[1]}): baseline={x}, candidate={y}" for k, x, y in diff))
    fmt = lambda v: "—" if v is None else f"{v:,.1f}"
    out += ["", "## Стоимость и задержки (оценка по usage; см. отчёт о границах измерения)", "", "| | Baseline | Candidate |", "|---|---:|---:|"]
    for k, lab in (("agent_cost", "Расход агента, ₽ (оценка)"), ("cost_per_success", "На успешный сценарий, ₽"), ("input_tokens", "Входные токены"), ("output_tokens", "Выходные токены"),
                   ("p50_ttft_ms", "p50 первого текста, мс"), ("p95_ttft_ms", "p95 первого текста, мс"), ("p50_total_ms", "p50 полной длительности, мс"), ("p95_total_ms", "p95 полной длительности, мс"),
                   ("judge_cost", "Расход судьи, ₽ (отдельно)")):
        out.append(f"| {lab} | {fmt(clb[k])} | {fmt(clc[k])} |")
    out.append(f"\nТокены оценены локально хотя бы в одном вызове: baseline={clb['tokens_estimated_any']}, candidate={clc['tokens_estimated_any']}.")
    ok, reasons = decide(mb, mc, clb, clc, crit)
    out += ["", f"## Решение по критериям: {'ПРИНЯТЬ candidate' if ok else 'НЕ ПРИНИМАТЬ candidate'}", ""] + [f"- {r}" for r in reasons or ["все критерии выполнены"]]
    text = "\n".join(out)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        (Path(a.out).with_suffix(".json")).write_text(json.dumps({"accept": ok, "reasons": reasons, "baseline": mb, "candidate": mc}, ensure_ascii=False, default=lambda x: x), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
