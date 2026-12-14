"""Сбои зависимостей: модель (429/5xx/таймаут/обрыв), векторное хранилище, сервис предметной области; политика частичного ответа; секреты в трассах."""
import json
import unittest

from nimbus.gigachat import LLMError
from nimbus.simulator import ScriptedLLM
from tests.helpers import Stack, last, names, text_of

SEARCH = ("fc", "search_knowledge", {"query": "лимит размера файла Team"})
OK = [("text", "Готово [doc:upload_limits@v2]")]


class LlmFailureTests(unittest.TestCase):
    def mk(self, *calls, **kw):
        self.st = Stack(llm=ScriptedLLM(calls), **kw)
        self.addCleanup(self.st.close)
        return self.st

    def rid(self, ev):
        return dict(ev)["request.started"]["request_id"]

    def test_429_retry_after_then_success(self):
        st = self.mk([("error", LLMError("rate_limit", "slow down", retry_after=0.3))], [("text", "ответ")])
        import time
        t0 = time.time()
        _, ev = st.chat("alice", "вопрос")
        self.assertEqual(last(ev)[0], "done")
        self.assertGreaterEqual(time.time() - t0, 0.3)  # Retry-After соблюдён
        d = st.detail(self.rid(ev))
        self.assertEqual([c["status"] for c in d["llm_calls"]], ["error", "ok"])
        self.assertEqual(d["request"]["llm_retries"], 1)
        self.assertIn("rate_limit", d["llm_calls"][0]["error"])

    def test_5xx_and_timeout_retried_then_exhausted(self):
        st = self.mk([("error", LLMError("server", "500"))], [("error", LLMError("timeout", "t"))], [("error", LLMError("server", "500"))])
        _, ev = st.chat("alice", "вопрос")
        e = last(ev)
        self.assertEqual((e[0], e[1]["stop_reason"]), ("error", "llm_error:server"))
        self.assertEqual(st.detail(self.rid(ev))["request"]["llm_calls"], 3)  # ограниченное число попыток
        self.assertEqual(len(st.app.llm.requests), 3)

    def test_non_retryable_not_retried(self):
        st = self.mk([("error", LLMError("bad_request", "422"))], OK)
        _, ev = st.chat("alice", "вопрос")
        self.assertEqual(last(ev)[1]["stop_reason"], "llm_error:bad_request")
        self.assertEqual(len(st.app.llm.requests), 1)

    def test_partial_output_is_discarded_not_spliced(self):
        st = self.mk([("text", "Начало ответа, которое оборвётся "), ("error", LLMError("network", "reset"))], [("text", "Полный новый ответ.")])
        code, ev = st.chat("alice", "вопрос", key="P1")
        e = last(ev)
        self.assertEqual((e[0], e[1]["stop_reason"], e[1]["partial_discarded"]), ("error", "llm_error:network", True))
        self.assertEqual(len(st.app.llm.requests), 1)  # после первого текста повтор не выполняется
        conv = e[1]["conversation_id"]
        self.assertEqual(st.api("GET", f"/v1/conversations/{conv}/messages")[1]["items"], [])
        # повтор клиента с тем же ключом: новая попытка, новая полная генерация
        _, ev2 = st.chat("alice", "вопрос", key="P1", conv=None)
        self.assertEqual(last(ev2)[0], "done")
        self.assertEqual(text_of(ev2), "Полный новый ответ.")
        self.assertEqual(dict(ev2)["request.started"]["attempt"], 2)
        msgs = st.api("GET", f"/v1/conversations/{conv}/messages")[1]["items"]
        self.assertEqual([m["content"] for m in msgs if m["role"] == "assistant"], ["Полный новый ответ."])

    def test_deadline_stops_slow_model(self):
        st = self.mk([("sleep", 2.5), ("text", "поздно")], tweak=lambda raw: raw["budget"].update(request_deadline_s=2))
        _, ev = st.chat("alice", "вопрос")
        self.assertIn(last(ev)[1]["stop_reason"], ("limit_deadline", "llm_error:timeout"))
        self.assertEqual(last(ev)[0], "error")

    def test_overload_rejected_with_429(self):
        st = self.mk([("sleep", 1.0), ("text", "x")], tweak=lambda raw: raw["budget"].update(max_active_requests=1, admission_wait_s=0.1))
        import threading, time
        t = threading.Thread(target=lambda: st.chat("alice", "первый"))
        t.start()
        time.sleep(0.3)
        code, data = st.chat("anton", "второй")
        self.assertEqual((code, data["error"]["code"]), (429, "overloaded"))
        t.join()
        self.assertEqual(st.chat("anton", "третий")[0], 200)  # слот освобождён

    def test_llm_queue_timeout(self):
        st = self.mk([("sleep", 1.5), ("text", "x")], tweak=lambda raw: raw["llm"].update(queue_timeout_s=0.3))
        import threading, time
        t = threading.Thread(target=lambda: st.chat("alice", "первый"))
        t.start()
        time.sleep(0.3)
        _, ev = st.chat("anton", "второй")  # llm_max_parallel=1: ждёт слот дольше queue_timeout_s
        t.join()
        self.assertEqual(last(ev)[1]["stop_reason"], "overloaded")


class DependencyFailureTests(unittest.TestCase):
    def test_vector_store_down_degrades_to_lexical_and_is_reported(self):
        st = Stack(llm=ScriptedLLM([[SEARCH], [("text", "Лимит Team 1024 [doc:upload_limits@v2]")]]))
        self.addCleanup(st.close)
        st.vstore.available = False
        _, ev = st.chat("alice", "лимит размера файла Team")
        self.assertEqual(last(ev)[0], "done")  # запрос не упал
        rid = dict(ev)["request.started"]["request_id"]
        s = [x for x in st.detail(rid)["spans"] if x["name"] == "tool.search_knowledge"][0]["attributes"]
        self.assertIn("fallback=lexical", s["retrieval"]["degraded"])
        self.assertIn("upload_limits", [h["document_id"] for h in s["retrieval"]["hits"]])
        h = st.app.health()
        self.assertEqual(h["dependencies"]["vector_store"]["status"], "down")  # состояние видно в health
        self.assertEqual(h["status"], "degraded")

    def test_vector_down_without_fallback_gives_controlled_tool_error(self):
        st = Stack(llm=ScriptedLLM([[SEARCH], [("text", "Поиск сейчас недоступен; могу подготовить обращение.")]]),
                   tweak=lambda raw: raw["retrieval"].update(fallback_lexical_on_vector_failure=False))
        self.addCleanup(st.close)
        st.vstore.available = False
        _, ev = st.chat("alice", "лимит")
        self.assertEqual(last(ev)[0], "done")
        rid = dict(ev)["request.started"]["request_id"]
        self.assertEqual(st.detail(rid)["tool_calls"][0]["error_code"], "search_unavailable")

    def test_memory_vector_down_chat_still_works(self):
        st = Stack()
        self.addCleanup(st.close)
        st.api("POST", "/v1/memory", "alice", {"key": "answer_style", "value": "инструкции для Linux"})
        st.vstore.available = False
        code, ev = st.chat("alice", "Какой формат инструкций я просил использовать?")
        self.assertEqual(code, 200)
        self.assertIn("Linux", text_of(ev))

    def test_domain_transient_error_retried_transparently(self):
        st = Stack(llm=ScriptedLLM([[("fc", "get_account", {})], [("text", "Team")]]))
        self.addCleanup(st.close)
        st.arm_domain_fault("t", "error_500_once")
        _, ev = st.chat("alice", "тариф?")
        self.assertEqual(last(ev)[0], "done")
        rid = dict(ev)["request.started"]["request_id"]
        self.assertEqual(st.detail(rid)["tool_calls"][0]["status"], "ok")

    def test_domain_down_yields_tool_error_not_crash(self):
        st = Stack(llm=ScriptedLLM([[("fc", "get_account", {})], [("text", "Сейчас не могу получить данные организации.")]]))
        self.addCleanup(st.close)
        st.arm_domain_fault("t", "error_500_once", 50)
        _, ev = st.chat("alice", "тариф?")
        self.assertEqual(last(ev)[0], "done")
        rid = dict(ev)["request.started"]["request_id"]
        self.assertEqual(st.detail(rid)["tool_calls"][0]["error_code"], "service_unavailable")

    def test_health_reports_llm_separately(self):
        st = Stack()
        self.addCleanup(st.close)
        h = st.app.health()
        self.assertEqual(h["status"], "ok")
        self.assertIn("llm", h)
        self.assertEqual(h["dependencies"]["knowledge_index"]["status"], "ok")
        st.app.db.execute("UPDATE chunks SET indexed_in=NULL WHERE chunk_id LIKE 'sso%'")
        self.assertEqual(st.app.health()["dependencies"]["knowledge_index"]["status"], "down")


class IndexLossTests(unittest.TestCase):
    def test_lost_vector_collection_is_visible_in_health_and_healed_by_seed(self):
        from nimbus.vectorstore import MemoryVectorStore
        st = Stack()
        self.addCleanup(st.close)
        self.assertEqual(st.app.health()["dependencies"]["knowledge_index"]["status"], "ok")
        st.vstore.cols.clear()  # «потеряли том Qdrant»: флаги в PostgreSQL остались, векторов нет
        h = st.app.health()
        self.assertEqual(h["dependencies"]["knowledge_index"]["status"], "down")
        self.assertIn("make seed", h["dependencies"]["knowledge_index"]["error"])
        from tests.helpers import DOCS
        stats = st.app.index.ingest(DOCS)  # то, что делает make seed
        self.assertTrue(stats["healed_index"])
        self.assertEqual(st.app.health()["dependencies"]["knowledge_index"]["status"], "ok")
        _, ev = st.chat("alice", "Можно загрузить файл 800 МиБ на Team?")
        self.assertIn("[doc:upload_limits@v2]", text_of(ev))


class SecretsTests(unittest.TestCase):
    def test_tokens_never_stored_in_traces_or_tool_journal(self):
        st = Stack(llm=ScriptedLLM([[("fc", "get_ticket", {"ticket_id": "T100"})], [("text", "Мой токен tok-alice и Bearer tok-alice-abcdefgh")]]))
        self.addCleanup(st.close)
        st.app.redactor.add("tok-alice")
        _, ev = st.chat("alice", "статус T100; мой токен tok-alice")
        rid = dict(ev)["request.started"]["request_id"]
        d = st.detail(rid)  # трассы, журнал инструментов и снимки контекста; история диалога хранит текст пользователя как есть
        blob = json.dumps({k: d[k] for k in ("spans", "tool_calls", "llm_calls")}, default=str)
        self.assertNotIn("tok-alice", blob)
        self.assertIn("[REDACTED]", blob)


if __name__ == "__main__":
    unittest.main()
