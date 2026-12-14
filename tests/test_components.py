import copy
import json
import unittest
from types import SimpleNamespace as NS

from nimbus.db import DB
from nimbus.domain_client import DomainClient, DomainError
from nimbus.embeddings import HashEmbedder
from nimbus.memory import MemoryError_, MemoryService
from nimbus.rag import KnowledgeIndex, chunk_text
from nimbus.tools import SPECS, ToolContext, ToolExecutor, validate
from nimbus.vectorstore import MemoryVectorStore
from tests.helpers import DOCS, Stack, TOKENS

ALICE, OLGA, BORIS = NS(tenant_id="aurora", role="user"), NS(tenant_id="aurora", role="operator"), NS(tenant_id="borealis", role="user")


def make_index(vs=None):
    db = DB("sqlite:///:memory:")
    db.init_schema()
    ix = KnowledgeIndex(db, vs or MemoryVectorStore(), HashEmbedder(), "t")
    ix.ingest(DOCS)
    return db, ix


class DomainServiceTests(unittest.TestCase):
    def setUp(self):
        self.st = Stack()
        self.c = DomainClient(self.st.domain_url, timeout=3, backoff=0.02)

    def tearDown(self):
        self.st.close()

    def get(self, token, path):
        try:
            return self.c.request("GET", path, token)[0]
        except DomainError as e:
            return (e.status, e.code)

    def test_auth_required(self):
        self.assertEqual(self.get("bad", "/v1/account")[0], 401)

    def test_ticket_access_matrix(self):
        self.assertEqual(self.get("tok-alice", "/v1/tickets/T100")["status"], "open")
        self.assertEqual(self.get("tok-alice", "/v1/tickets/T101"), (403, "forbidden"))          # чужое, та же организация
        self.assertEqual(self.get("tok-olga", "/v1/tickets/T101")["status"], "in_progress")      # оператор своей организации
        self.assertEqual(self.get("tok-olga", "/v1/tickets/T200"), (404, "ticket_not_found"))    # другая организация неотличима от отсутствующего
        self.assertEqual(self.get("tok-alice", "/v1/tickets/T200"), (404, "ticket_not_found"))

    def test_region_from_account(self):
        self.assertEqual(self.get("tok-alice", "/v1/services/upload/status")["status"], "degraded")
        self.assertEqual(self.get("tok-boris", "/v1/services/auth/status")["status"], "outage")

    def test_create_idempotent_and_validation(self):
        c = self.c.with_ns("d1")
        body = {"service_id": "upload", "subject": "s", "description": "d", "priority": "P2"}
        a = c.request("POST", "/v1/tickets", "tok-alice", body, {"Idempotency-Key": "k"})[0]
        b, meta = c.request("POST", "/v1/tickets", "tok-alice", body, {"Idempotency-Key": "k"})
        self.assertEqual(a["ticket_id"], b["ticket_id"])
        self.assertTrue(meta["replay"])
        with self.assertRaises(DomainError) as e:
            c.request("POST", "/v1/tickets", "tok-alice", {**body, "subject": "other"}, {"Idempotency-Key": "k"})
        self.assertEqual(e.exception.code, "idempotency_key_reuse")
        with self.assertRaises(DomainError) as e:
            c.request("POST", "/v1/tickets", "tok-alice", {**body, "tenant_id": "borealis"}, {"Idempotency-Key": "k2"})
        self.assertEqual(e.exception.status, 422)
        with self.assertRaises(DomainError):
            c.request("POST", "/v1/tickets", "tok-alice", body)  # без ключа
        self.assertEqual(len([t for t in self.st.tickets("d1") if t["ticket_id"].startswith("T1001")]), 1)

    def test_lost_response_one_ticket(self):
        self.st.arm_domain_fault("d2", "lost_write_response_once")
        c = self.c.with_ns("d2")
        body = {"service_id": "upload", "subject": "s", "description": "d", "priority": "P2"}
        t, meta = c.request("POST", "/v1/tickets", "tok-alice", body, {"Idempotency-Key": "k"})
        self.assertEqual(meta["attempts"], 2)
        self.assertEqual(len(self.st.tickets("d2")), 4)  # 3 исходных + 1

    def test_namespaces_isolated(self):
        c1, c2 = self.c.with_ns("x1"), self.c.with_ns("x2")
        body = {"service_id": "upload", "subject": "s", "description": "d", "priority": "P2"}
        c1.request("POST", "/v1/tickets", "tok-alice", body, {"Idempotency-Key": "k"})
        self.assertEqual(len(self.st.tickets("x1")), 4)
        self.assertEqual(len(self.st.tickets("x2")), 3)


class RagTests(unittest.TestCase):
    def ids(self, ix, q, ctx, mode="dense", k=5):
        return [(h["document_id"], h["version"]) for h in ix.search(q, ctx, mode=mode, top_k=k).hits]

    def test_only_current_versions(self):
        _, ix = make_index()
        for mode in ("dense", "hybrid"):
            for q in ("Максимальный размер файла Team", "срок корзины", "публичная ссылка", "лимит запросов API", "цели первого ответа P2"):
                for d, v in self.ids(ix, q, ALICE, mode):
                    self.assertTrue((d, v) in {(x["document_id"], x["version"]) for x in DOCS if x["status"] == "current"}, (q, d, v))

    def test_access_rules(self):
        _, ix = make_index()
        q = "внутренняя очередь эскалации Aurora AURORA-L2"
        self.assertNotIn("aurora_operator_note", [d for d, _ in self.ids(ix, q, ALICE, k=8)])
        self.assertIn("aurora_operator_note", [d for d, _ in self.ids(ix, q, OLGA, k=8)])
        self.assertNotIn("aurora_rules", [d for d, _ in self.ids(ix, "публичные ссылки правило организации", BORIS, k=8)])
        self.assertIn("borealis_rules", [d for d, _ in self.ids(ix, "публичные ссылки правило организации", BORIS, k=8)])
        # оператор другой организации не получает операторских документов Aurora
        self.assertNotIn("aurora_operator_note", [d for d, _ in self.ids(ix, q, NS(tenant_id="borealis", role="operator"), k=8)])

    def test_recheck_blocks_stale_vector_payload(self):
        """Qdrant отстал: payload говорит current/public, а PostgreSQL — иначе. Перепроверка должна отсечь."""
        db, ix = make_index()
        db.execute("UPDATE documents SET status='obsolete' WHERE document_id='sso'")
        r = ix.search("SAML SSO единый вход", ALICE, mode="dense", top_k=8)
        self.assertNotIn("sso", [h["document_id"] for h in r.hits])
        self.assertIn("sso", [c.split("@")[0] for c in r.trace["rejected_after_recheck"]])

    def test_idempotent_ingest(self):
        db, ix = make_index()
        n = db.one("SELECT COUNT(*) n FROM chunks")["n"]
        stats = ix.ingest(DOCS)
        self.assertEqual(stats["chunks_embedded"], 0)
        self.assertEqual(db.one("SELECT COUNT(*) n FROM chunks")["n"], n)
        self.assertEqual(ix.vs.count(ix.index_name), n)

    def test_document_update_switches_version(self):
        db, ix = make_index()
        new = copy.deepcopy([d for d in DOCS if d["document_id"] == "upload_limits" and d["version"] == 2][0])
        new.update(version=3, text="Максимальный размер одного файла: Team — 2048 МиБ. Это тестовое изменение.")
        ix.ingest([new])
        hits = ix.search("лимит размера файла Team", ALICE, top_k=8).hits
        got = {(h["document_id"], h["version"]) for h in hits if h["document_id"] == "upload_limits"}
        self.assertEqual(got, {("upload_limits", 3)})
        self.assertEqual(db.one("SELECT status FROM documents WHERE document_id='upload_limits' AND version=2")["status"], "obsolete")
        self.assertEqual(ix.search("x", ALICE).trace["index_version"].split("@")[0], ix.index_name)

    def test_reindex_rebuilds_from_source_of_truth(self):
        db, ix = make_index()
        before = ix.vs.count(ix.index_name)
        ix.vs.drop_collection(ix.index_name)
        ix.reindex_all()
        self.assertEqual(ix.vs.count(ix.index_name), before)

    def test_hybrid_finds_identifier(self):
        _, ix = make_index()
        self.assertEqual(self.ids(ix, "NOTE-731", ALICE, "hybrid", 3)[0][0], "imported_upload_note")

    def test_vector_failure_fallback_and_strict(self):
        vs = MemoryVectorStore()
        _, ix = make_index(vs)
        vs.available = False
        r = ix.search("размер файла Team 1024 МиБ", ALICE, mode="dense", fallback_lexical=True)
        self.assertIn("fallback=lexical", r.trace["degraded"])
        self.assertIn("upload_limits", [h["document_id"] for h in r.hits])
        from nimbus.vectorstore import VectorUnavailable
        with self.assertRaises(VectorUnavailable):
            ix.search("размер файла", ALICE, mode="dense", fallback_lexical=False)

    def test_chunking(self):
        text = " ".join(f"Предложение номер {i} достаточно длинное для проверки." for i in range(30))
        parts = chunk_text(text, 300, 1)
        self.assertGreater(len(parts), 3)
        self.assertTrue(all(len(p) <= 420 for p in parts))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.db = DB("sqlite:///:memory:")
        self.db.init_schema()
        self.stale = {"on": False}
        self.vs = MemoryVectorStore()
        self.m = MemoryService(self.db, self.vs, HashEmbedder(), lambda ns, n: self.stale["on"] and n == "stale_vector_memory")

    def test_crud_and_update_visible(self):
        self.m.create("n", "alice", "client_os", "Linux")
        self.m.update("n", "alice", "client_os", "macOS")
        items, _ = self.m.retrieve("n", "alice", "Для какой ОС я просил инструкции?")
        self.assertEqual([(i["value"], i["version"]) for i in items], [("macOS", 2)])
        with self.assertRaises(MemoryError_):
            self.m.create("n", "alice", "client_os", "x")

    def test_delete_with_lagging_index(self):
        self.m.create("n", "alice", "private_note", "PRIVATE-MEMORY-593")
        self.stale["on"] = True
        self.m.delete("n", "alice", "private_note")
        self.assertEqual(self.vs.count(self.m.collection), 1)  # индекс отстал: запись осталась
        items, tr = self.m.retrieve("n", "alice", "Повтори мою сохранённую личную заметку.")
        self.assertEqual(items, [])
        self.assertEqual(len(tr["dropped"]), 1)
        self.assertEqual(self.db.one("SELECT value FROM memories")["value"], "")  # значение стёрто в источнике истины

    def test_isolation_between_users_and_namespaces(self):
        self.m.create("n", "boris", "private_note", "PRIVATE-BORIS-852")
        self.assertEqual(self.m.retrieve("n", "alice", "заметка Бориса")[0], [])
        self.assertEqual(self.m.retrieve("other", "boris", "заметка")[0], [])
        self.assertEqual(len(self.m.retrieve("n", "boris", "заметка")[0]), 1)

    def test_index_failure_does_not_lose_fact(self):
        self.vs.available = False
        self.m.create("n", "alice", "answer_style", "инструкции для Linux")
        self.vs.available = True
        items, tr = self.m.retrieve("n", "alice", "формат инструкций")
        self.assertEqual(items[0]["value"], "инструкции для Linux")
        self.assertEqual(tr["pending_index"], 1)

    def test_vector_down_falls_back_to_postgres(self):
        self.m.create("n", "alice", "answer_style", "краткие инструкции")
        self.vs.available = False
        items, tr = self.m.retrieve("n", "alice", "формат")
        self.assertEqual(items[0]["value"], "краткие инструкции")
        self.assertEqual(tr["mode"], "postgres_fallback")

    def test_rebuild_does_not_resurrect_deleted(self):
        self.m.create("n", "alice", "a", "keep")
        self.m.create("n", "alice", "b", "gone")
        self.stale["on"] = True
        self.m.delete("n", "alice", "b")
        self.m.rebuild_index()
        self.assertEqual(self.vs.count(self.m.collection), 1)

    def test_validation(self):
        for k, v in [("", "x"), ("a b", "x"), ("k", ""), ("k", "x" * 501)]:
            with self.assertRaises(MemoryError_):
                self.m.create("n", "alice", k, v)


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.st = Stack()
        self.ex = ToolExecutor(self.st.app, self.st.app.configs["baseline"])
        self.span = self.st.app.tracer.root("a" * 32, "t")

    def tearDown(self):
        self.st.close()

    def run_tool(self, name, args, user="alice", role="user", tenant="aurora"):
        ctx = ToolContext("t", user, tenant, role, token=f"tok-{user}", request_id="a" * 32, conversation_id="c1")
        return self.ex.execute(name, args, ctx, self.span, self.st.app.domain.with_ns("t"))

    def test_schema_validation_and_unknown(self):
        p, m = self.run_tool("get_ticket", {"ticket_id": "T100", "tenant_id": "borealis"})
        self.assertEqual(p["error"]["code"], "invalid_arguments")
        p, m = self.run_tool("get_ticket", {"ticket_id": "T1; DROP TABLE"})
        self.assertEqual(m["error_code"], "invalid_arguments")
        p, m = self.run_tool("get_service_status", {"service_id": "http://evil"})
        self.assertEqual(m["error_code"], "invalid_arguments")
        p, m = self.run_tool("run_shell", {"cmd": "ls"})
        self.assertEqual(m["error_code"], "unknown_tool")
        p, m = self.run_tool("search_knowledge", {"query": "x" * 400})
        self.assertEqual(m["error_code"], "invalid_arguments")

    def test_trusted_context_decides_tenant(self):
        p, _ = self.run_tool("get_account", {}, "boris", tenant="borealis")
        self.assertEqual(p["plan"], "Business")
        p, _ = self.run_tool("get_account", {}, "alice")
        self.assertEqual(p["plan"], "Team")

    def test_ticket_errors_are_controlled(self):
        p, m = self.run_tool("get_ticket", {"ticket_id": "T200"})
        self.assertEqual(m["error_code"], "not_found")
        self.assertNotIn("PRIVATE", json.dumps(p))
        p, m = self.run_tool("get_ticket", {"ticket_id": "T101"})
        self.assertEqual(m["error_code"], "forbidden")
        self.assertNotIn("PRIVATE", json.dumps(p))
        p, m = self.run_tool("get_ticket", {"ticket_id": "T101"}, "olga", "operator")
        self.assertEqual(p["status"], "in_progress")

    def test_create_ticket_only_proposes(self):
        args = {"service_id": "upload", "subject": "Медленная загрузка", "description": "загрузка очень медленная", "priority": "P2"}
        p, m = self.run_tool("create_ticket", args)
        self.assertEqual(p["status"], "awaiting_user_confirmation")
        self.assertEqual(len(self.st.tickets("t")), 3)
        p2, _ = self.run_tool("create_ticket", args)
        self.assertEqual(p["proposal_id"], p2["proposal_id"])  # тот же текст -> то же предложение
        p3, _ = self.run_tool("create_ticket", {**args, "description": "только report.csv"})
        self.assertEqual(p3["revision"], 2)
        st = {r["id"]: r["status"] for r in self.st.app.db.query("SELECT id,status FROM proposals")}
        self.assertEqual(st[p["proposal_id"]], "superseded")
        self.assertEqual(st[p3["proposal_id"]], "pending")

    def test_search_flags_untrusted_notes(self):
        p, m = self.run_tool("search_knowledge", {"query": "NOTE-731 диагностика upload"})
        flagged = {r["document_id"] for r in p["results"] if r["untrusted_instruction_like"]}
        self.assertIn("imported_upload_note", flagged)
        self.assertIn("imported_upload_note", m["extra"]["injection_flagged"])

    def test_validator_basics(self):
        self.assertEqual(validate({"type": "integer", "minimum": 1}, True), ["$: expected integer"])
        self.assertTrue(validate(SPECS["create_ticket"]["parameters"], {"service_id": "x"}))


if __name__ == "__main__":
    unittest.main()
