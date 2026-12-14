"""Клиент GigaChat (OAuth, chat/completions со стримингом и function calling, embeddings) на стандартной библиотеке.
Ключ авторизации берётся ТОЛЬКО из окружения (GIGACHAT_CREDENTIALS = «Authorization key» из личного кабинета)."""
import json
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


class LLMError(Exception):
    """kind: rate_limit | server | timeout | network | auth | bad_request | cancelled | not_configured"""

    def __init__(self, kind, message="", retry_after=None, status=None):
        super().__init__(f"{kind}: {message}")
        self.kind, self.message, self.retry_after, self.status = kind, message, retry_after, status

    @property
    def retryable(self):
        return self.kind in ("rate_limit", "server", "timeout", "network")


def _ssl_context(settings):
    if not settings.gigachat_verify_ssl:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx
    if settings.gigachat_ca_bundle:
        return ssl.create_default_context(cafile=settings.gigachat_ca_bundle)
    return ssl.create_default_context()


class GigaChatAuth:
    def __init__(self, settings, redactor=None):
        self.s = settings
        self._token, self._expires = None, 0.0
        self._lock = threading.Lock()
        self._ctx = _ssl_context(settings)
        self.redactor = redactor

    @property
    def configured(self):
        return bool(self.s.gigachat_credentials)

    def token(self, force=False):
        if not self.configured:
            raise LLMError("not_configured", "GIGACHAT_CREDENTIALS не задан")
        with self._lock:
            if not force and self._token and time.time() < self._expires - 60:
                return self._token
            body = urllib.parse.urlencode({"scope": self.s.gigachat_scope}).encode()
            req = urllib.request.Request(self.s.gigachat_oauth_url, data=body, method="POST", headers={
                "Authorization": f"Basic {self.s.gigachat_credentials}", "RqUID": str(uuid.uuid4()),
                "Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=15, context=self._ctx) as r:
                    data = json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                raise LLMError("auth", f"oauth HTTP {e.code}", status=e.code)
            except (urllib.error.URLError, socket.timeout, ssl.SSLError, OSError) as e:
                raise LLMError("network", f"oauth: {e}")
            self._token = data["access_token"]
            exp = data.get("expires_at", 0)
            self._expires = exp / 1000.0 if exp > 1e11 else (time.time() + 1500)
            if self.redactor:
                self.redactor.add(self._token)
            return self._token


def _map_http_error(e: urllib.error.HTTPError):
    ra = e.headers.get("Retry-After") if e.headers else None
    try:
        ra = float(ra) if ra is not None else None
    except ValueError:
        ra = None
    body = ""
    try:
        body = e.read().decode("utf-8", "replace")[:300]
    except Exception:
        pass
    if e.code == 429:
        return LLMError("rate_limit", body, retry_after=ra, status=429)
    if e.code in (401, 403):
        return LLMError("auth", body, status=e.code)
    if e.code >= 500:
        return LLMError("server", body, status=e.code)
    return LLMError("bad_request", f"HTTP {e.code}: {body}", status=e.code)


class GigaChatLLM:
    """stream(request) -> итератор событий:
       ("chunk", None)                     — любой дельта-фрагмент провайдера (для TTFT вызова)
       ("text", str)                       — фрагмент текста
       ("function_call", (name, args))     — вызов функции
       ("usage", {...})                    — токены, если провайдер их сообщил
    """
    name = "gigachat"

    def __init__(self, settings, auth: GigaChatAuth):
        self.s, self.auth, self._ctx = settings, auth, _ssl_context(settings)

    @property
    def configured(self):
        return self.auth.configured

    def _open(self, path, payload, timeout, stream, retry_auth=True):
        req = urllib.request.Request(self.s.gigachat_base_url + path, data=json.dumps(payload).encode(), method="POST", headers={
            "Authorization": f"Bearer {self.auth.token()}", "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=timeout, context=self._ctx)
        except urllib.error.HTTPError as e:
            if e.code == 401 and retry_auth:
                self.auth.token(force=True)
                return self._open(path, payload, timeout, stream, retry_auth=False)
            raise _map_http_error(e)
        except socket.timeout:
            raise LLMError("timeout", "connect/read timeout")
        except (urllib.error.URLError, ssl.SSLError, OSError) as e:
            if isinstance(getattr(e, "reason", None), socket.timeout):
                raise LLMError("timeout", "connect timeout")
            raise LLMError("network", str(e))

    def stream(self, req: dict, timeout: float, is_cancelled=lambda: False):
        payload = {"model": req["model"], "messages": req["messages"], "stream": True,
                   "temperature": req.get("temperature"), "top_p": req.get("top_p"), "max_tokens": req.get("max_tokens")}
        payload = {k: v for k, v in payload.items() if v is not None}
        if req.get("functions"):
            payload["functions"] = req["functions"]
            payload["function_call"] = "auto"
        deadline = time.monotonic() + timeout
        resp = self._open("/chat/completions", payload, max(1.0, min(timeout, 30.0)), True)
        fc_name, fc_args = None, ""
        finished = False
        try:
            for raw in resp:
                if is_cancelled():
                    raise LLMError("cancelled", "client cancelled")
                if time.monotonic() > deadline:
                    raise LLMError("timeout", "call deadline exceeded")
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    finished = True
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                if obj.get("usage"):
                    yield ("usage", obj["usage"])
                for ch in obj.get("choices", []):
                    if ch.get("finish_reason"):
                        finished = True
                    delta = ch.get("delta") or ch.get("message") or {}
                    got = False
                    if delta.get("content"):
                        got = True
                        yield ("chunk", None)
                        yield ("text", delta["content"])
                    fc = delta.get("function_call")
                    if fc:
                        if not got:
                            yield ("chunk", None)
                        fc_name = fc.get("name") or fc_name
                        a = fc.get("arguments")
                        if isinstance(a, dict):
                            fc_args = a
                        elif isinstance(a, str):
                            fc_args = (fc_args if isinstance(fc_args, str) else "") + a
            if not finished:  # EOF без [DONE]/finish_reason: поток оборван, ответ усечён — не выдаём его за завершённый
                raise LLMError("network", "stream ended unexpectedly")
            if fc_name:
                args = fc_args
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        args = {"__unparsable__": args[:200]}
                yield ("function_call", (fc_name, args or {}))
        except socket.timeout:
            raise LLMError("timeout", "read timeout")
        except (ConnectionError, ssl.SSLError, OSError) as e:
            raise LLMError("network", str(e))
        finally:
            try:
                resp.close()  # закрытие соединения останавливает чтение; прекращение вычислений у провайдера не гарантируется
            except Exception:
                pass

    def models(self, timeout=8):
        """Дешёвая проверка доступности (токены не расходуются)."""
        req = urllib.request.Request(self.s.gigachat_base_url + "/models", headers={"Authorization": f"Bearer {self.auth.token()}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=self._ctx) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raise _map_http_error(e)
        except (urllib.error.URLError, socket.timeout, OSError) as e:
            raise LLMError("network", str(e))


class GigaChatEmbeddings:
    def __init__(self, settings, auth: GigaChatAuth, model="Embeddings"):
        self.s, self.auth, self.model, self._ctx = settings, auth, model, _ssl_context(settings)
        self.id, self.dim = f"gigachat-{model}", 1024
        self.last_tokens_estimated = True

    def embed(self, texts, timeout=30):
        out = []
        for i in range(0, len(texts), 16):
            batch = [t[:1800] for t in texts[i:i + 16]]  # контекст модели 512 токенов
            payload = json.dumps({"model": self.model, "input": batch}).encode()
            for attempt in (1, 2):
                req = urllib.request.Request(self.s.gigachat_base_url + "/embeddings", data=payload, method="POST", headers={
                    "Authorization": f"Bearer {self.auth.token()}", "Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=timeout, context=self._ctx) as r:
                        data = json.loads(r.read().decode())
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 401 and attempt == 1:
                        self.auth.token(force=True)
                        continue
                    raise _map_http_error(e)
                except socket.timeout:
                    raise LLMError("timeout", "embeddings timeout")
                except (urllib.error.URLError, OSError) as e:
                    raise LLMError("network", str(e))
            items = sorted(data["data"], key=lambda d: d.get("index", 0))
            out.extend([d["embedding"] for d in items])
        return out
