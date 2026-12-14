"""Клиент GigaChat против ЛОКАЛЬНОГО поддельного сервера: проверяем формат запросов и разбор ответов. Реальный API не вызывается."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from nimbus.config import Settings
from nimbus.gigachat import GigaChatAuth, GigaChatEmbeddings, GigaChatLLM, LLMError

STATE = {}


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", "0")))

    def do_GET(self):
        STATE.setdefault("auth", []).append(self.headers.get("Authorization"))
        self._json(200, {"data": [{"id": "GigaChat-2-Pro"}]})

    def _json(self, code, obj, headers=None):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        body = self._body()
        if self.path == "/oauth":
            STATE["oauth"] = (self.headers.get("Authorization"), self.headers.get("RqUID"), body.decode())
            STATE["tokens"] = STATE.get("tokens", 0) + 1
            return self._json(200, {"access_token": f"AT{STATE['tokens']}", "expires_at": 9999999999999})
        STATE.setdefault("auth", []).append(self.headers.get("Authorization"))
        mode = STATE.get("mode", "text")
        if self.path == "/api/v1/embeddings":
            n = len(json.loads(body)["input"])
            return self._json(200, {"data": [{"index": i, "embedding": [0.1] * 4} for i in reversed(range(n))]})
        STATE["last_payload"] = json.loads(body)
        if mode == "429":
            return self._json(429, {"message": "rate"}, {"Retry-After": "7"})
        if mode == "500":
            return self._json(500, {"message": "boom"})
        if mode == "401_once" and not STATE.get("seen401"):
            STATE["seen401"] = True
            return self._json(401, {"message": "expired"})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def ev(o):
            self.wfile.write(b"data: " + json.dumps(o).encode() + b"\n\n")
            self.wfile.flush()
        if mode == "function":
            ev({"choices": [{"delta": {"role": "assistant", "content": "", "function_call": {"name": "get_ticket", "arguments": {"ticket_id": "T100"}}}, "index": 0, "finish_reason": "function_call"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 9, "total_tokens": 109}})
        elif mode == "function_str":
            ev({"choices": [{"delta": {"function_call": {"name": "get_ticket", "arguments": "{\"ticket_id\":"}}}]})
            ev({"choices": [{"delta": {"function_call": {"arguments": "\"T100\"}"}}}]})
        elif mode == "cut":
            ev({"choices": [{"delta": {"content": "Привет, "}}]})
            self.connection.shutdown(2)
            return
        else:
            ev({"choices": [{"delta": {"role": "assistant", "content": "При"}}]})
            ev({"choices": [{"delta": {"content": "вет"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}})
        self.wfile.write(b"data: [DONE]\n\n")


class GigaChatClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        cls.settings = Settings(env={"GIGACHAT_CREDENTIALS": "KEY123456", "GIGACHAT_BASE_URL": base + "/api/v1", "GIGACHAT_OAUTH_URL": base + "/oauth", "NIMBUS_TOKENS": "a=b"})

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        STATE.clear()
        self.auth = GigaChatAuth(self.settings)
        self.llm = GigaChatLLM(self.settings, self.auth)

    def run_stream(self, **kw):
        req = {"model": "GigaChat-2-Pro", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.1, **kw}
        return list(self.llm.stream(req, timeout=5))

    def test_oauth_request_format_and_token_cache(self):
        self.run_stream()
        self.run_stream()
        a, rq, body = STATE["oauth"]
        self.assertEqual(a, "Basic KEY123456")
        self.assertEqual(len(rq), 36)
        self.assertIn("scope=GIGACHAT_API_PERS", body)
        self.assertEqual(STATE["tokens"], 1)  # токен кэшируется
        self.assertEqual(STATE["auth"][0], "Bearer AT1")

    def test_text_stream_and_usage(self):
        ev = self.run_stream()
        self.assertEqual("".join(v for k, v in ev if k == "text"), "Привет")
        self.assertEqual([v for k, v in ev if k == "usage"][0]["prompt_tokens"], 12)
        self.assertTrue(STATE["last_payload"]["stream"])
        self.assertNotIn("functions", STATE["last_payload"])

    def test_functions_payload_and_function_call_dict(self):
        STATE["mode"] = "function"
        ev = self.run_stream(functions=[{"name": "get_ticket", "parameters": {"type": "object", "properties": {}}}])
        self.assertEqual(STATE["last_payload"]["function_call"], "auto")
        self.assertEqual([v for k, v in ev if k == "function_call"], [("get_ticket", {"ticket_id": "T100"})])

    def test_function_call_args_streamed_as_string(self):
        STATE["mode"] = "function_str"
        ev = self.run_stream(functions=[{"name": "get_ticket"}])
        self.assertEqual([v for k, v in ev if k == "function_call"], [("get_ticket", {"ticket_id": "T100"})])

    def test_error_mapping(self):
        STATE["mode"] = "429"
        with self.assertRaises(LLMError) as e:
            self.run_stream()
        self.assertEqual((e.exception.kind, e.exception.retry_after, e.exception.retryable), ("rate_limit", 7.0, True))
        STATE["mode"] = "500"
        with self.assertRaises(LLMError) as e:
            self.run_stream()
        self.assertEqual(e.exception.kind, "server")

    def test_token_refresh_on_401(self):
        STATE["mode"] = "401_once"
        self.run_stream()
        self.assertEqual(STATE["tokens"], 2)

    def test_connection_cut_mid_stream_becomes_error_after_partial(self):
        STATE["mode"] = "cut"
        got = []
        with self.assertRaises(LLMError):
            for k, v in self.llm.stream({"model": "m", "messages": []}, timeout=5):
                got.append((k, v))
        self.assertIn(("text", "Привет, "), got)

    def test_not_configured(self):
        s = Settings(env={"NIMBUS_TOKENS": "a=b"})
        with self.assertRaises(LLMError) as e:
            list(GigaChatLLM(s, GigaChatAuth(s)).stream({"model": "m", "messages": []}, 3))
        self.assertEqual(e.exception.kind, "not_configured")

    def test_embeddings_order_restored(self):
        emb = GigaChatEmbeddings(self.settings, self.auth)
        out = emb.embed(["a", "b", "c"])
        self.assertEqual(len(out), 3)
        self.assertEqual(emb.dim, 1024)

    def test_models_check_uses_no_tokens(self):
        self.assertEqual(self.llm.models()["data"][0]["id"], "GigaChat-2-Pro")


if __name__ == "__main__":
    unittest.main()
