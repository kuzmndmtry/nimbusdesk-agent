"""HTTP API (стандартная библиотека). Потоковая выдача — SSE (text/event-stream).

События SSE (служебные отделены от текста ответа; TTFT считается только по первому непустому `text`):
  request.started  {request_id, conversation_id, config_version, attempt}
  status           {stage: context|thinking|search_started, ...}        — служебное
  tool.call / tool.result                                              — служебное
  proposal         {proposal_id, content_hash, revision, payload, confirm}
  text             {delta}                                             — фрагмент ответа
  sources          {cited, unsupported, retrieved}
  done             {state: completed, usage, ttft_ms, total_ms}        — терминальное (успех)
  error            {state: failed|cancelled, stop_reason, message, partial_discarded}   — терминальное
Если `error` пришёл после `text`, ранее полученный текст нужно отбросить (partial_discarded=true): в историю он не попадает."""
import json
import re
import select
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .agent import Cancel
from .bootstrap import build
from .service import ApiError
from .tools import ToolContext
from .util import now


class Handler(BaseHTTPRequestHandler):
    app = None
    server_version = "nimbus-agent/1.0"

    def log_message(self, fmt, *a):
        pass

    # ---------------------------------------------------------------- утилиты
    def _json(self, code, obj, headers=None):
        body = json.dumps(obj, ensure_ascii=False, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length", "0") or 0)
        if n > 65536:
            raise ApiError(413, "body_too_large", "тело запроса больше 64 КБ")
        try:
            return json.loads(self.rfile.read(n).decode("utf-8") or "{}") if n else {}
        except ValueError:
            raise ApiError(400, "invalid_json", "тело запроса не является JSON")

    def _token(self):
        h = self.headers.get("Authorization", "")
        return h[7:].strip() if h.startswith("Bearer ") else None

    def _ns(self):
        return (self.headers.get("X-Namespace") or "default") if self.app.s.allow_test_overrides else "default"

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_PUT(self):
        self._dispatch("PUT")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def _dispatch(self, method):
        path = self.path.split("?")[0].rstrip("/") or "/"
        try:
            if path == "/healthz" and method == "GET":
                h = self.app.health()
                return self._json(200 if h["status"] == "ok" else 503, h)
            ident = self.app.authenticate(self._token())
            ns = self._ns()
            if path == "/v1/chat" and method == "POST":
                return self._chat(ident, ns)
            if path == "/v1/conversations" and method == "GET":
                return self._json(200, {"items": self.app.list_conversations(ident, ns)})
            m = re.fullmatch(r"/v1/conversations/([0-9a-f]{32})/messages", path)
            if m and method == "GET":
                return self._json(200, {"items": self.app.get_messages(ident, ns, m.group(1))})
            m = re.fullmatch(r"/v1/requests/([0-9a-f]{32})", path)
            if m and method == "GET":
                return self._json(200, self.app.get_request(ident, ns, m.group(1)))
            m = re.fullmatch(r"/v1/requests/([0-9a-f]{32})/cancel", path)
            if m and method == "POST":
                return self._json(202, self.app.cancel_request(ident, ns, m.group(1)))
            if path == "/v1/memory":
                if method == "GET":
                    return self._json(200, self.app.memory_op(ident, ns, "list"))
                if method == "POST":
                    b = self._body()
                    return self._json(201, self.app.memory_op(ident, ns, "create", b.get("key"), b.get("value")))
            m = re.fullmatch(r"/v1/memory/([^/]{1,64})", path)
            if m and method == "PUT":
                return self._json(200, self.app.memory_op(ident, ns, "update", m.group(1), self._body().get("value")))
            if m and method == "DELETE":
                return self._json(200, self.app.memory_op(ident, ns, "delete", m.group(1)))
            m = re.fullmatch(r"/v1/proposals/([0-9a-f]{32})", path)
            if m and method == "GET":
                return self._json(200, self.app.get_proposal(ident, ns, m.group(1)))
            m = re.fullmatch(r"/v1/proposals/([0-9a-f]{32})/confirm", path)
            if m and method == "POST":
                b = self._body()
                return self._json(200, self.app.confirm_proposal(ident, ns, m.group(1), b.get("content_hash"), b.get("idempotency_key") or self.headers.get("Idempotency-Key")))
            if path.startswith("/v1/_test/") and self.app.s.allow_test_overrides:
                return self._test(method, path, ident, ns)
            raise ApiError(404, "not_found", "нет такого маршрута")
        except ApiError as e:
            self._json(e.status, {"error": {"code": e.code, "message": e.message, **e.extra}}, e.headers)
        except (BrokenPipeError, ConnectionError):
            pass
        except Exception as e:  # непредвиденное — 500 без утечки деталей
            try:
                self._json(500, {"error": {"code": "internal_error", "message": type(e).__name__}})
            except Exception:
                pass

    # ---------------------------------------------------------------- чат (SSE)
    def _chat(self, ident, ns):
        body = self._body()
        prep = self.app.prepare_chat(ident, body, ns, self.headers.get("X-Config"), self.headers.get("Idempotency-Key"))
        cancel = Cancel()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        stop_watch = threading.Event()
        threading.Thread(target=self._watch_disconnect, args=(cancel, stop_watch), daemon=True).start()

        def emit(event, data):
            self.wfile.write(f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n".encode())
            self.wfile.flush()

        try:
            self.app.run_prepared(prep, emit, cancel)
        finally:
            stop_watch.set()

    def _watch_disconnect(self, cancel, stop):
        """Обрыв соединения клиентом -> отмена цикла агента (не бесконечная работа в фоне)."""
        sock = self.connection
        while not stop.is_set():
            try:
                r, _, _ = select.select([sock], [], [], 0.25)
                if r:
                    data = sock.recv(1, socket.MSG_PEEK)
                    if data == b"":
                        cancel.set("client_disconnect")
                        return
                    time.sleep(0.25)
            except (OSError, ValueError):
                cancel.set("client_disconnect")
                return

    # ---------------------------------------------------------------- тестовые маршруты
    def _test(self, method, path, ident, ns):
        app = self.app
        if path == "/v1/_test/fault" and method == "POST":
            b = self._body()
            if b.get("type") != "stale_vector_memory":
                raise ApiError(422, "unknown_fault", "поддерживается stale_vector_memory")
            app.arm_fault(b.get("ns") or ns, b["type"])
            return self._json(200, {"armed": b})
        m = re.fullmatch(r"/v1/_test/requests/([0-9a-f]{32})", path)
        if m and method == "GET":
            return self._json(200, app.test_request_detail(ns, m.group(1)))
        if path == "/v1/_test/state" and method == "GET":
            return self._json(200, app.test_state(ns))
        if path == "/v1/_test/search" and method == "POST":
            b = self._body()
            cfg, _ = app.pick_config(self.headers.get("X-Config"))
            r = cfg.section("retrieval")
            ctx = ToolContext(ns=ns, user_id=ident.user_id, tenant_id=ident.tenant_id, role=ident.role)
            res = app.index.search(b["query"], ctx, mode=r["mode"], top_k=int(b.get("top_k", r["top_k"])), pool=r["candidate_pool"], min_score=r["min_score"], rrf_k=r["rrf_k"],
                                   fallback_lexical=r["fallback_lexical_on_vector_failure"])
            return self._json(200, {"hits": res.trace["hits"], "trace": res.trace})
        raise ApiError(404, "not_found")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128


def make_server(app, host="127.0.0.1", port=0):
    handler = type("H", (Handler,), {"app": app})
    return Server((host, port), handler)


def main():
    app = build()
    srv = make_server(app, app.s.host, app.s.port)
    print(f"nimbus agent listening on {app.s.host}:{app.s.port}; config={app.active_name}; llm={app.llm.name}; embedder={app.emb.id}", file=sys.stderr, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
