"""HTTP-клиент сервиса предметной области. Токен пользователя пробрасывается как есть: организацию определяет СЕРВЕР."""
import json
import socket
import time
import urllib.error
import urllib.request


class DomainError(Exception):
    def __init__(self, code, message="", status=None, retryable=False):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.status, self.retryable = code, message, status, retryable


class DomainClient:
    def __init__(self, base_url, timeout=5.0, max_attempts=3, total_deadline=20.0, backoff=0.3, ns_header=None):
        self.base, self.timeout, self.max_attempts, self.total_deadline, self.backoff = base_url.rstrip("/"), timeout, max_attempts, total_deadline, backoff
        self.ns_header = ns_header

    def with_ns(self, ns):
        c = DomainClient(self.base, self.timeout, self.max_attempts, self.total_deadline, self.backoff, ns)
        return c

    def _once(self, method, path, token, body=None, headers=None):
        h = {"Authorization": f"Bearer {token}", "Accept": "application/json", **(headers or {})}
        if self.ns_header:
            h["X-Namespace"] = self.ns_header
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, json.loads(r.read().decode() or "{}"), dict(r.headers)
        except urllib.error.HTTPError as e:
            try:
                payload = json.loads(e.read().decode() or "{}")
            except ValueError:
                payload = {}
            err = payload.get("error", {}) if isinstance(payload, dict) else {}
            ra = e.headers.get("Retry-After")
            if e.code == 429 or e.code >= 500:
                d = DomainError(err.get("code", f"http_{e.code}"), err.get("message", ""), e.code, retryable=True)
                d.retry_after = float(ra) if ra and ra.replace(".", "", 1).isdigit() else None
                raise d
            raise DomainError(err.get("code", f"http_{e.code}"), err.get("message", ""), e.code)
        except (socket.timeout, TimeoutError):
            raise DomainError("timeout", "domain service timeout", retryable=True)
        except (urllib.error.URLError, ConnectionError, OSError, http_client_errors()) as e:
            raise DomainError("unavailable", str(e), retryable=True)

    def request(self, method, path, token, body=None, headers=None, on_retry=None):
        """Ограниченные повторы с общим сроком. Запись безопасна для повтора только с Idempotency-Key (передаётся вызывающим)."""
        start, last = time.monotonic(), None
        for attempt in range(1, self.max_attempts + 1):
            try:
                status, payload, hdrs = self._once(method, path, token, body, headers)
                return payload, {"attempts": attempt, "replay": hdrs.get("Idempotent-Replay") == "true", "status": status}
            except DomainError as e:
                last = e
                if not e.retryable or attempt == self.max_attempts:
                    break
                wait = max(getattr(e, "retry_after", None) or 0, self.backoff * attempt)
                if time.monotonic() - start + wait > self.total_deadline:
                    break
                if on_retry:
                    on_retry(attempt, e)
                time.sleep(wait)
        raise last

    def ping(self):
        req = urllib.request.Request(self.base + "/healthz")
        with urllib.request.urlopen(req, timeout=3) as r:
            return r.status == 200


def http_client_errors():
    import http.client
    return http.client.HTTPException
