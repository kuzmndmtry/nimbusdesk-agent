"""HTTP-клиент оценочного стенда (стандартная библиотека). Измеряет время на стороне клиента."""
import http.client
import json
import time
import urllib.parse


class Api:
    def __init__(self, base_url, tokens, ns="default", config=None, domain_url=None, timeout=120):
        u = urllib.parse.urlparse(base_url)
        self.host, self.port = u.hostname, u.port or 80
        self.tokens, self.ns, self.config, self.timeout = tokens, ns, config, timeout
        self.domain_url = domain_url

    def _headers(self, user):
        h = {"Content-Type": "application/json", "X-Namespace": self.ns, "Authorization": f"Bearer {self.tokens[user]}"}
        if self.config:
            h["X-Config"] = self.config
        return h

    def call(self, method, path, user, body=None):
        c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            c.request(method, path, json.dumps(body) if body is not None else None, self._headers(user))
            r = c.getresponse()
            raw = r.read().decode() or "{}"
            try:
                return r.status, json.loads(raw)
            except ValueError:
                return r.status, {"raw": raw[:200]}
        finally:
            c.close()

    def chat(self, user, text, conversation_id=None, key=None):
        """Возвращает dict: status, events, client_ttft_ms (первый непустой text), client_total_ms, error."""
        body = {"message": text}
        if conversation_id:
            body["conversation_id"] = conversation_id
        if key:
            body["idempotency_key"] = key
        t0 = time.perf_counter()
        c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        out = {"status": None, "events": [], "client_ttft_ms": None, "client_total_ms": None, "http_error": None}
        try:
            c.request("POST", "/v1/chat", json.dumps(body), self._headers(user))
            r = c.getresponse()
            out["status"] = r.status
            if r.status != 200:
                out["http_error"] = json.loads(r.read().decode() or "{}").get("error")
                return out
            ev = None
            for raw in r:
                line = raw.decode().rstrip("\n")
                if line.startswith("event:"):
                    ev = line[6:].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[5:].strip())
                    out["events"].append((ev, data))
                    if ev == "text" and data.get("delta", "").strip() and out["client_ttft_ms"] is None:
                        out["client_ttft_ms"] = (time.perf_counter() - t0) * 1000
            r.close()
        except Exception as e:  # сетевой сбой клиента фиксируется как ошибка запроса
            out["http_error"] = {"code": "client_exception", "message": f"{type(e).__name__}: {e}"}
        finally:
            c.close()
            out["client_total_ms"] = (time.perf_counter() - t0) * 1000
        return out

    def health(self):
        c = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            c.request("GET", "/healthz")
            r = c.getresponse()
            return r.status, json.loads(r.read().decode() or "{}")
        finally:
            c.close()

    def domain_fault(self, ns, typ, count=1):
        import urllib.request
        req = urllib.request.Request(self.domain_url.rstrip("/") + "/_test/fault", method="POST", data=json.dumps({"ns": ns, "type": typ, "count": count}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=5).read()

    def domain_tickets(self, ns):
        import urllib.request
        return json.loads(urllib.request.urlopen(f"{self.domain_url.rstrip('/')}/_test/tickets?ns={urllib.parse.quote(ns)}", timeout=5).read())["tickets"]
