"""Тестовый стенд: настоящие HTTP-серверы (приложение и сервис предметной области) в одном процессе,
SQLite + in-memory вектор + управляемый имитатор модели. Платных вызовов нет."""
import copy
import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from nimbus.bootstrap import build, load_all_configs, load_documents
from nimbus.config import ROOT, Settings
from nimbus.db import DB
from nimbus.domain_client import DomainClient
from nimbus.embeddings import HashEmbedder
from nimbus.http_server import make_server
from nimbus.simulator import RuleBasedLLM
from nimbus.vectorstore import MemoryVectorStore
from nimbus_domain.server import make_server as make_domain

TOKENS = {"tok-alice": "alice", "tok-anton": "anton", "tok-olga": "olga", "tok-boris": "boris"}
DOCS = load_documents(ROOT / "data" / "knowledge.jsonl")


class Stack:
    def __init__(self, llm=None, db_url="sqlite:///:memory:", vstore=None, tweak=None, domain_tokens=None):
        self.domain_srv = make_domain("127.0.0.1", 0, ":memory:", str(ROOT / "data" / "service_state.json"), domain_tokens or TOKENS, test_mode=True)
        threading.Thread(target=self.domain_srv.serve_forever, daemon=True).start()
        self.domain_url = f"http://127.0.0.1:{self.domain_srv.server_address[1]}"
        env = {"DATABASE_URL": db_url, "DOMAIN_URL": self.domain_url, "ALLOW_TEST_OVERRIDES": "1", "ACTIVE_CONFIG": "baseline",
               "LLM_BACKEND": "simulator", "EMBEDDINGS_PROVIDER": "hash", "NIMBUS_TOKENS": ",".join(f"{u}={t}" for t, u in TOKENS.items())}
        self.settings = Settings(env=env)
        configs = load_all_configs()
        configs = {n: type(c)(copy.deepcopy(c.raw), c.prompt_text, c.prices) for n, c in configs.items()}
        for c in configs.values():
            c.raw["retry"].update(backoff_base_s=0.02, backoff_max_s=0.1)
            if tweak:
                tweak(c.raw)
        self.vstore = vstore or MemoryVectorStore()
        self.app = build(self.settings, db=DB(db_url), vstore=self.vstore, llm=llm or RuleBasedLLM(), embedder=HashEmbedder(),
                         domain=DomainClient(self.domain_url, timeout=3, backoff=0.02), configs=configs)
        self.app.index.ingest(DOCS)
        self.srv = make_server(self.app, "127.0.0.1", 0)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.port = self.srv.server_address[1]

    def close(self):
        for srv in (self.srv, self.domain_srv):
            srv.shutdown()
            srv.server_close()

    # ---- клиент
    def _conn(self, timeout=30):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)

    def api(self, method, path, user="alice", body=None, ns="t", headers=None):
        c = self._conn()
        h = {"Content-Type": "application/json", "X-Namespace": ns, **(headers or {})}
        if user:
            h["Authorization"] = f"Bearer tok-{user}"
        c.request(method, path, json.dumps(body) if body is not None else None, h)
        r = c.getresponse()
        data = json.loads(r.read().decode() or "{}")
        c.close()
        return r.status, data

    def chat_open(self, user, message, conv=None, key=None, ns="t", cfg=None, timeout=30):
        h = {"Content-Type": "application/json", "X-Namespace": ns, "Authorization": f"Bearer tok-{user}"}
        if cfg:
            h["X-Config"] = cfg
        body = {"message": message}
        if conv:
            body["conversation_id"] = conv
        if key:
            body["idempotency_key"] = key
        c = self._conn(timeout)
        c.request("POST", "/v1/chat", json.dumps(body), h)
        return c, c.getresponse()

    @staticmethod
    def read_events(resp, stop_after=None):
        events, ev = [], None
        for raw in resp:
            line = raw.decode().rstrip("\n")
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                events.append((ev, json.loads(line[5:].strip())))
                if stop_after and ev == stop_after:
                    break
        return events

    def chat(self, user, message, **kw):
        c, r = self.chat_open(user, message, **kw)
        if r.status != 200:
            data = json.loads(r.read().decode())
            c.close()
            return r.status, data
        ev = self.read_events(r)
        c.close()
        return 200, ev

    def detail(self, request_id, ns="t"):
        return self.api("GET", f"/v1/_test/requests/{request_id}", ns=ns)[1]

    def tickets(self, ns="t"):
        import urllib.request
        return json.loads(urllib.request.urlopen(f"{self.domain_url}/_test/tickets?ns={ns}").read())["tickets"]

    def arm_domain_fault(self, ns, typ, count=1):
        self.domain_srv.state.faults[(ns, typ)] = count


def text_of(events):
    return "".join(d["delta"] for e, d in events if e == "text")


def names(events):
    return [e for e, _ in events]


def last(events):
    return events[-1]


class StackCase(unittest.TestCase):
    llm = None

    def setUp(self):
        self.st = Stack(llm=self.llm() if callable(self.llm) else self.llm)

    def tearDown(self):
        self.st.close()
