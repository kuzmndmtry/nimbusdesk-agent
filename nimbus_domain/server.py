"""Отдельный HTTP-сервис предметной области NimbusDesk поверх data/service_state.json.
Аутентификация: непрозрачные токены из окружения (NIMBUS_TOKENS=alice=...,olga=...). Организация и пользователь определяются
ТОЛЬКО по токену. Состояние постоянное (SQLite-файл). Создание обращения идемпотентно по заголовку Idempotency-Key.

Тестовые возможности (DOMAIN_TEST_MODE=1): X-Namespace (изолированное пространство с копией исходного состояния),
POST /_test/fault (внедрение сбоев), GET /_test/tickets."""
import json
import os
import re
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from nimbus.util import canonical_json, sha256

PRIORITIES = {"P1", "P2", "P3"}
SERVICES = {"upload", "auth", "search"}
FAULTS = ("lost_write_response_once", "error_500_once", "rate_limit_once", "slow_once")


class DomainState:
    def __init__(self, db_path, state_file, tokens, test_mode=False):
        self.state = json.loads(Path(state_file).read_text(encoding="utf-8"))
        self.ident = {i["user_id"]: i for i in self.state["identities"]}
        self.by_token = {t: self.ident[u] for t, u in tokens.items() if u in self.ident}
        self.test_mode = test_mode
        self.lock = threading.RLock()
        self.faults = {}  # (ns, name) -> remaining
        self.db = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS tickets (ns TEXT, ticket_id TEXT, user_id TEXT, tenant_id TEXT, service_id TEXT, subject TEXT,
                description TEXT, priority TEXT, status TEXT, created_at REAL, PRIMARY KEY (ns, ticket_id));
            CREATE TABLE IF NOT EXISTS idem (ns TEXT, user_id TEXT, key TEXT, req_hash TEXT, ticket_id TEXT, PRIMARY KEY (ns, user_id, key));
            CREATE TABLE IF NOT EXISTS ns_seeded (ns TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS counters (ns TEXT PRIMARY KEY, next_id INTEGER);""")

    def seed(self, ns="default"):
        """Идемпотентно: INSERT OR IGNORE, существующие и новые обращения не затрагиваются."""
        with self.lock:
            for t in self.state["tickets"]:
                self.db.execute("INSERT OR IGNORE INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?)", (ns, t["ticket_id"], t["user_id"], t["tenant_id"], t["service_id"],
                                t["subject"], t["description"], t["priority"], t["status"], 0))
            self.db.execute("INSERT OR IGNORE INTO counters VALUES (?,?)", (ns, 1001))
            self.db.execute("INSERT OR IGNORE INTO ns_seeded VALUES (?)", (ns,))

    def ensure_ns(self, ns):
        if not self.db.execute("SELECT 1 FROM ns_seeded WHERE ns=?", (ns,)).fetchone():
            self.seed(ns)

    def take_fault(self, ns, name):
        with self.lock:
            n = self.faults.get((ns, name), 0)
            if n > 0:
                self.faults[(ns, name)] = n - 1
                return True
        return False

    def account(self, tenant):
        return next(a for a in self.state["accounts"] if a["tenant_id"] == tenant)


class Handler(BaseHTTPRequestHandler):
    server_version = "nimbus-domain/1.0"
    st: DomainState = None

    def log_message(self, *a):
        pass

    def _send(self, code, obj, headers=None):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, error, msg="", headers=None):
        self._send(code, {"error": {"code": error, "message": msg}}, headers)

    def _ns(self):
        if self.st.test_mode:
            return self.headers.get("X-Namespace") or "default"
        return "default"

    def _auth(self):
        h = self.headers.get("Authorization", "")
        ident = self.st.by_token.get(h[7:].strip()) if h.startswith("Bearer ") else None
        if not ident:
            self._err(401, "unauthorized", "invalid or missing token")
        return ident

    def _drop_connection(self):
        try:
            self.connection.shutdown(2)
        except OSError:
            pass
        self.close_connection = True

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def _route(self, method):
        st, path = self.st, self.path.split("?")[0]
        if path == "/healthz":
            return self._send(200, {"status": "ok"})
        if path == "/_admin/seed" and method == "POST":
            st.seed("default")
            return self._send(200, {"status": "seeded"})
        if path.startswith("/_test/"):
            return self._test(method, path)
        ident = self._auth()
        if not ident:
            return
        ns = self._ns()
        st.ensure_ns(ns)
        # внедрённые сбои (только тестовый режим)
        if st.test_mode:
            if st.take_fault(ns, "rate_limit_once"):
                return self._err(429, "rate_limited", "try later", {"Retry-After": "1"})
            if st.take_fault(ns, "error_500_once"):
                return self._err(500, "internal", "injected")
            if st.take_fault(ns, "slow_once"):
                time.sleep(3)
        m = re.fullmatch(r"/v1/tickets/([A-Za-z0-9_-]{1,32})", path)
        if path == "/v1/account" and method == "GET":
            acc = st.account(ident["tenant_id"])
            return self._send(200, {k: acc[k] for k in ("tenant_id", "name", "plan", "region", "storage_used_gib", "storage_limit_gib")})
        m_s = re.fullmatch(r"/v1/services/([^/]{1,40})/status", path)
        if m_s and method == "GET":
            sid = m_s.group(1)
            if sid not in SERVICES:
                return self._err(404, "unknown_service", f"service_id must be one of {sorted(SERVICES)}")
            region = st.account(ident["tenant_id"])["region"]
            row = next(s for s in st.state["service_statuses"] if s["service_id"] == sid and s["region"] == region)
            return self._send(200, row)
        if m and method == "GET":
            return self._get_ticket(m.group(1), ident, ns)
        if path == "/v1/tickets" and method == "POST":
            return self._create_ticket(ident, ns)
        self._err(404, "not_found", "no such route")

    def _get_ticket(self, tid, ident, ns):
        row = self.st.db.execute("SELECT * FROM tickets WHERE ns=? AND ticket_id=?", (ns, tid)).fetchone()
        # чужая организация: неотличимо от отсутствующего обращения
        if not row or row["tenant_id"] != ident["tenant_id"]:
            return self._err(404, "ticket_not_found", "ticket not found")
        if row["user_id"] != ident["user_id"] and ident["role"] != "operator":
            return self._err(403, "forbidden", "ticket belongs to another user")
        self._send(200, {k: row[k] for k in ("ticket_id", "user_id", "tenant_id", "service_id", "subject", "description", "priority", "status")})

    def _create_ticket(self, ident, ns):
        st = self.st
        key = self.headers.get("Idempotency-Key")
        if not key or len(key) > 128:
            return self._err(400, "idempotency_key_required", "Idempotency-Key header is required")
        try:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode() or "{}")
        except ValueError:
            return self._err(400, "invalid_json")
        errs = []
        for f in ("service_id", "subject", "description", "priority"):
            if not isinstance(body.get(f), str) or not body[f].strip():
                errs.append(f"{f}: required string")
        if not errs:
            if body["service_id"] not in SERVICES:
                errs.append("service_id: unknown")
            if body["priority"] not in PRIORITIES:
                errs.append("priority: must be P1|P2|P3")
            if len(body["subject"]) > 200 or len(body["description"]) > 4000:
                errs.append("subject/description: too long")
        extra = set(body) - {"service_id", "subject", "description", "priority"}
        if extra:
            errs.append(f"unexpected fields: {sorted(extra)}")  # user_id/tenant_id из тела не принимаются
        if errs:
            return self._err(422, "validation_error", "; ".join(errs))
        req_hash = sha256(canonical_json(body))
        with st.lock:  # проверка ключа и вставка — атомарно
            prev = st.db.execute("SELECT req_hash, ticket_id FROM idem WHERE ns=? AND user_id=? AND key=?", (ns, ident["user_id"], key)).fetchone()
            if prev:
                if prev["req_hash"] != req_hash:
                    return self._err(422, "idempotency_key_reuse", "same key with different payload")
                row = st.db.execute("SELECT * FROM tickets WHERE ns=? AND ticket_id=?", (ns, prev["ticket_id"])).fetchone()
                return self._send(200, {k: row[k] for k in ("ticket_id", "user_id", "tenant_id", "service_id", "subject", "description", "priority", "status")}, {"Idempotent-Replay": "true"})
            nxt = st.db.execute("SELECT next_id FROM counters WHERE ns=?", (ns,)).fetchone()["next_id"]
            tid = f"T{nxt}"
            st.db.execute("BEGIN IMMEDIATE")
            try:
                st.db.execute("UPDATE counters SET next_id=? WHERE ns=?", (nxt + 1, ns))
                st.db.execute("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?)", (ns, tid, ident["user_id"], ident["tenant_id"], body["service_id"], body["subject"], body["description"], body["priority"], "open", time.time()))
                st.db.execute("INSERT INTO idem VALUES (?,?,?,?,?)", (ns, ident["user_id"], key, req_hash, tid))
                st.db.execute("COMMIT")
            except Exception:
                st.db.execute("ROLLBACK")
                raise
        # сбой «потерянный ответ»: запись зафиксирована, соединение закрывается до передачи результата
        if st.test_mode and st.take_fault(ns, "lost_write_response_once"):
            return self._drop_connection()
        self._send(201, {"ticket_id": tid, "user_id": ident["user_id"], "tenant_id": ident["tenant_id"], "service_id": body["service_id"],
                         "subject": body["subject"], "description": body["description"], "priority": body["priority"], "status": "open"})

    def _test(self, method, path):
        st = self.st
        if not st.test_mode:
            return self._err(404, "not_found")
        if path == "/_test/fault" and method == "POST":
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode() or "{}")
            if body.get("type") not in FAULTS:
                return self._err(422, "unknown_fault", str(FAULTS))
            st.faults[(body.get("ns", "default"), body["type"])] = int(body.get("count", 1))
            return self._send(200, {"armed": body})
        if path == "/_test/tickets" and method == "GET":
            ns = (self.path.split("ns=")[1].split("&")[0]) if "ns=" in self.path else "default"
            st.ensure_ns(ns)
            rows = st.db.execute("SELECT * FROM tickets WHERE ns=? ORDER BY ticket_id", (ns,)).fetchall()
            return self._send(200, {"tickets": [dict(r) for r in rows]})
        self._err(404, "not_found")


def make_server(host, port, db_path, state_file, tokens, test_mode=False):
    st = DomainState(db_path, state_file, tokens, test_mode)
    st.seed("default")
    handler = type("H", (Handler,), {"st": st})
    srv = ThreadingHTTPServer((host, port), handler)
    srv.daemon_threads = True
    srv.state = st
    return srv


def main():
    tokens = {}
    for pair in os.environ.get("NIMBUS_TOKENS", "").split(","):
        if "=" in pair:
            u, t = pair.split("=", 1)
            tokens[t.strip()] = u.strip()
    if not tokens:
        print("NIMBUS_TOKENS не задан (см. make env)", file=sys.stderr)
        sys.exit(2)
    srv = make_server(os.environ.get("HOST", "0.0.0.0"), int(os.environ.get("PORT", "8081")), os.environ.get("DOMAIN_DB", "/data/domain.db"),
                      os.environ.get("STATE_FILE", "data/service_state.json"), tokens, os.environ.get("DOMAIN_TEST_MODE", "0") == "1")
    print("domain service listening", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
