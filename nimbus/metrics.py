"""Агрегаты из таблиц requests/llm_calls/tool_calls: python -m nimbus.metrics [--since-minutes 60] [--config baseline]"""
import argparse
import json
import os
import time
from collections import Counter

from .db import DB
from .util import pct


def summarize(db, since=None, config=None):
    where, params = "WHERE 1=1", []
    if since:
        where += " AND created_at > ?"
        params.append(time.time() - since * 60)
    if config:
        where += " AND config_name = ?"
        params.append(config)
    rows = db.query(f"SELECT * FROM requests {where}", tuple(params))
    out = {"requests": len(rows), "by_state": dict(Counter(r["state"] for r in rows)), "by_stop_reason": dict(Counter(r["stop_reason"] for r in rows)),
           "by_config_version": dict(Counter(r["config_version"] for r in rows))}
    done = [r for r in rows if r["state"] == "completed"]
    for key in ("ttft_ms", "total_ms", "search_ms", "tools_ms"):
        vals = [r[key] for r in done]
        out[key] = {"p50": pct(vals, .5), "p95": pct(vals, .95)}
    out["tokens"] = {"input": sum(r["input_tokens"] for r in rows), "output": sum(r["output_tokens"] for r in rows), "any_estimated": any(r["tokens_estimated"] for r in rows)}
    out["cost_est"] = {"sum": sum(r["cost_est"] for r in rows), "currency": rows[0]["cost_currency"] if rows else None,
                       "per_completed": (sum(r["cost_est"] for r in rows) / len(done)) if done else None}
    out["llm_retries"], out["partial_discarded"] = sum(r["llm_retries"] for r in rows), sum(r["partial_discarded"] for r in rows)
    ids = [r["id"] for r in rows]
    if ids:
        ph = ",".join("?" * len(ids))
        out["tool_calls"] = dict(Counter(f"{t['name']}:{t['status']}" for t in db.query(f"SELECT name,status FROM tool_calls WHERE request_id IN ({ph})", tuple(ids))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since-minutes", type=float)
    ap.add_argument("--config")
    ap.add_argument("--database-url", default=os.environ.get("DATABASE_URL", "postgresql://nimbus:nimbus@localhost:5432/nimbus"))
    a = ap.parse_args()
    print(json.dumps(summarize(DB(a.database_url), a.since_minutes, a.config), ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
