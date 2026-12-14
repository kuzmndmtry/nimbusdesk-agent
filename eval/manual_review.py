"""Ручная проверка решений судьи: выборка 12 случаев в CSV (человек заполняет human_verdict: ok/fail), затем --summarize.
  python3 -m eval.manual_review results/<run> --out results/manual_review.csv
  python3 -m eval.manual_review --summarize results/manual_review.csv"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

from .compare import judged_ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--summarize")
    a = ap.parse_args(argv)
    if a.summarize:
        rows = list(csv.DictReader(open(a.summarize, encoding="utf-8")))
        done = [r for r in rows if r["human_verdict"].strip() in ("ok", "fail")]
        agree = sum(1 for r in done if r["human_verdict"].strip() == r["judge_verdict"])
        print(f"проверено вручную: {len(done)}/{len(rows)}; совпадений с судьёй: {agree}/{len(done)}")
        for r in done:
            if r["human_verdict"].strip() != r["judge_verdict"]:
                print(f"- расхождение {r['case_id']} a{r['attempt']}: судья={r['judge_verdict']}, человек={r['human_verdict']}: {r['comment']}")
        return 0
    recs = [json.loads(l) for l in (Path(a.run) / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if r.get("judge") and "error" not in r["judge"]]
    ok = [r for r in recs if judged_ok(r)]
    bad = [r for r in recs if not judged_ok(r)]
    rnd = random.Random(a.seed)
    pick = rnd.sample(ok, min(len(ok), a.n // 2)) + rnd.sample(bad, min(len(bad), a.n - min(len(ok), a.n // 2)))
    with open(a.out or "results/manual_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "attempt", "question", "answer", "required_facts", "judge_verdict", "judge_notes", "human_verdict", "comment"])
        for r in pick:
            qa = [(s.get("text"), s.get("answer")) for s in r["steps"] if s["operation"] == "message"]
            w.writerow([r["case_id"], r["attempt"], " | ".join(q for q, _ in qa), " | ".join((x or "")[:600] for _, x in qa), json.dumps([f.get("fact") for f in r["judge"].get("facts", [])], ensure_ascii=False),
                        "ok" if judged_ok(r) else "fail", r["judge"].get("notes", ""), "", ""])
    print(f"записано {len(pick)} строк; заполните human_verdict (ok|fail) и запустите --summarize")
    return 0


if __name__ == "__main__":
    sys.exit(main())
