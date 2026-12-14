"""Экспорт трасс из PostgreSQL в JSON: запрос, вызовы модели, журнал инструментов, span'ы (секреты замаскированы при записи).
  python3 scripts/export_traces.py --request <id> [--out results/traces]
  python3 scripts/export_traces.py --ns-prefix <prefix> [--case-like own-13]
  python3 scripts/export_traces.py --last 5"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nimbus.db import DB  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--request")
    ap.add_argument("--ns-prefix")
    ap.add_argument("--case-like")
    ap.add_argument("--last", type=int)
    ap.add_argument("--out", default="results/traces")
    ap.add_argument("--database-url", default=os.environ.get("DATABASE_URL", "postgresql://nimbus:nimbus@localhost:5432/nimbus"))
    a = ap.parse_args()
    db = DB(a.database_url)
    if a.request:
        ids = [a.request]
    elif a.ns_prefix:
        like = f"{a.ns_prefix}%" + (f"{a.case_like}%" if a.case_like else "")
        ids = [r["id"] for r in db.query("SELECT id FROM requests WHERE ns LIKE ? ORDER BY created_at", (like,))]
    else:
        ids = [r["id"] for r in db.query("SELECT id FROM requests ORDER BY created_at DESC LIMIT ?", (a.last or 5,))]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for rid in ids:
        spans = db.query("SELECT span_id,parent_id,name,start_ts,end_ts,status,attributes_json FROM spans WHERE trace_id=? ORDER BY start_ts", (rid,))
        for s in spans:
            s["attributes"] = json.loads(s.pop("attributes_json"))
        doc = {"trace_id": rid, "request": db.one("SELECT * FROM requests WHERE id=?", (rid,)), "llm_calls": db.query("SELECT * FROM llm_calls WHERE request_id=? ORDER BY step,attempt", (rid,)),
               "tool_calls": db.query("SELECT * FROM tool_calls WHERE request_id=? ORDER BY started_at", (rid,)), "spans": spans}
        (out / f"{rid}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"{out / (rid + '.json')}: {len(spans)} spans")


if __name__ == "__main__":
    main()
