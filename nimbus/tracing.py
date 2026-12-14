"""Трассировка: span'ы одного запроса связаны общим trace_id (= request_id).
Хранилище: таблица spans в PostgreSQL (экспорт: scripts/export_traces.py). Дополнительно — OTLP/HTTP JSON в Jaeger (best effort, не влияет на запрос)."""
import json
import queue
import threading
import time
import urllib.request
import uuid
from contextlib import contextmanager

from .util import now


def _attr(v):
    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, int):
        return {"intValue": str(v)}
    if isinstance(v, float):
        return {"doubleValue": v}
    if isinstance(v, str):
        return {"stringValue": v}
    return {"stringValue": json.dumps(v, ensure_ascii=False, default=str)}


class OtlpExporter:
    def __init__(self, url, service="nimbus-agent"):
        self.url, self.service = url.rstrip("/") + "/v1/traces", service
        self.q = queue.Queue(maxsize=2000)
        self.dropped = self.sent = self.failed = 0
        threading.Thread(target=self._loop, daemon=True, name="otlp").start()

    def submit(self, span):
        try:
            self.q.put_nowait(span)
        except queue.Full:
            self.dropped += 1

    def _loop(self):
        while True:
            batch = [self.q.get()]
            time.sleep(0.2)
            while len(batch) < 100:
                try:
                    batch.append(self.q.get_nowait())
                except queue.Empty:
                    break
            body = {"resourceSpans": [{"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": self.service}}]},
                                       "scopeSpans": [{"scope": {"name": "nimbus"}, "spans": [self._span(s) for s in batch]}]}]}
            try:
                req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=3).read()
                self.sent += len(batch)
            except Exception:
                self.failed += len(batch)

    @staticmethod
    def _span(s):
        return {"traceId": s["trace_id"], "spanId": s["span_id"], "parentSpanId": s["parent_id"] or "", "name": s["name"], "kind": 1,
                "startTimeUnixNano": str(int(s["start_ts"] * 1e9)), "endTimeUnixNano": str(int((s["end_ts"] or s["start_ts"]) * 1e9)),
                "attributes": [{"key": k, "value": _attr(v)} for k, v in s["attributes"].items()],
                "status": {"code": 2 if s["status"] == "error" else 1}}


class Span:
    def __init__(self, tracer, trace_id, name, parent_id=None, attrs=None):
        self.tracer, self.trace_id, self.name, self.parent_id = tracer, trace_id, name, parent_id
        self.span_id = uuid.uuid4().hex[:16]
        self.start = now()
        self.attrs = dict(attrs or {})
        self.status = "ok"
        self.ended = False

    def set(self, **kv):
        self.attrs.update(kv)
        return self

    def error(self, msg):
        self.status = "error"
        self.attrs["error"] = str(msg)[:500]
        return self

    def end(self):
        if self.ended:
            return
        self.ended = True
        self.tracer._persist(self)

    def child(self, name, **attrs):
        return Span(self.tracer, self.trace_id, name, self.span_id, attrs)


class Tracer:
    def __init__(self, db, redactor, exporter=None):
        self.db, self.redactor, self.exporter = db, redactor, exporter

    def root(self, trace_id, name, **attrs):
        return Span(self, trace_id, name, None, attrs)

    @contextmanager
    def span(self, parent: Span, name, **attrs):
        s = parent.child(name, **attrs)
        try:
            yield s
        except BaseException as e:
            s.error(f"{type(e).__name__}: {e}")
            raise
        finally:
            s.end()

    def _persist(self, s: Span):
        attrs = self.redactor.obj(s.attrs, max_len=12000)
        row = {"span_id": s.span_id, "trace_id": s.trace_id, "parent_id": s.parent_id, "name": s.name, "start_ts": s.start,
               "end_ts": now(), "status": s.status, "attributes": attrs}
        try:
            self.db.execute("INSERT INTO spans (span_id,trace_id,parent_id,name,start_ts,end_ts,status,attributes_json) VALUES (?,?,?,?,?,?,?,?)",
                            (row["span_id"], row["trace_id"], row["parent_id"], row["name"], row["start_ts"], row["end_ts"], row["status"],
                             json.dumps(attrs, ensure_ascii=False, default=str)))
        except Exception:
            pass  # трассировка не должна ронять запрос
        if self.exporter:
            self.exporter.submit(row)
