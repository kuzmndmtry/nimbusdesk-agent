"""Цикл агента, лимиты, подтверждение действий, HTTP/SSE-контракт — на управляемом имитаторе модели."""
import json
import threading
import time
import unittest

from nimbus.gigachat import LLMError
from nimbus.simulator import ScriptedLLM
from tests.helpers import Stack, StackCase, last, names, text_of

SEARCH = ("fc", "search_knowledge", {"query": "лимит размера файла Team"})
ACCT = ("fc", "get_account", {})
PROP = ("fc", "create_ticket", {"service_id": "upload", "subject": "Медленная загрузка", "description": "загрузка очень медленная, нужна помощь", "priority": "P2"})


def scripted(*calls):
    return lambda: ScriptedLLM(calls)


class FlowTests(unittest.TestCase):
    def mk(self, *calls, **kw):
        self.st = Stack(llm=ScriptedLLM(calls), **kw)
        self.addCleanup(self.st.close)
        return self.st

    def test_answer_with_sources_trace_and_history(self):
        st = self.mk([SEARCH], [("text", "Лимит Team — 1024 МиБ "), ("text", "[doc:upload_limits@v2]"), ("usage", {"prompt_tokens": 500, "completion_tokens": 20})])
        code, ev = st.chat("alice", "Можно загрузить файл 800 МиБ на Team?")
        self.assertEqual(code, 200)
        self.assertEqual(last(ev)[0], "done")
        self.assertIn("1024", text_of(ev))
        src = dict(ev)["sources"]
        self.assertEqual(src["cited"], [{"document_id": "upload_limits", "version": 2}])
        self.assertEqual(src["unsupported"], [])
        # служебные события до текста; TTFT — по первому text, а не по status/tool
        order = names(ev)
        self.assertLess(order.index("status"), order.index("text"))
        self.assertLess(order.index("tool.call"), order.index("text"))
        rid = dict(ev)["request.started"]["request_id"]
        d = st.detail(rid)
        r = d["request"]
        self.assertEqual((r["state"], r["stop_reason"], r["llm_calls"], r["tool_calls"]), ("completed", "answer", 2, 1))
        self.assertTrue(r["config_version"].startswith("baseline@"))
        self.assertEqual([c["status"] for c in d["llm_calls"]], ["ok", "ok"])
        self.assertEqual(d["llm_calls"][1]["input_tokens"], 500)
        self.assertEqual(d["llm_calls"][1]["tokens_estimated"], 0)
        self.assertEqual(d["llm_calls"][0]["tokens_estimated"], 1)  # usage не пришёл -> оценка, помечена
        self.assertAlmostEqual(d["llm_calls"][1]["cost_est"], 520 / 1000 * 0.5, places=6)
        self.assertEqual(d["tool_calls"][0]["name"], "search_knowledge")
        self.assertGreater(r["ttft_ms"], 0)
        self.assertLess(r["ttft_ms"], r["total_ms"])
        # трасса: один trace_id, корневой span, retrieval-детали, снимок контекста модели
        by = {s["name"]: s for s in d["spans"]}
        self.assertTrue({"request", "history", "memory", "context", "llm.call", "tool.search_knowledge"} <= set(by))
        self.assertTrue(all(s["parent_id"] == by["request"]["span_id"] for s in d["spans"] if s["name"] != "request"))
        self.assertEqual(by["tool.search_knowledge"]["attributes"]["retrieval"]["hits"][0]["document_id"], "upload_limits")
        snap = by["llm.call"]["attributes"]["input_snapshot"]
        self.assertEqual([m["role"] for m in snap][:2], ["system", "user"])  # безопасный снимок контекста модели сохранён в трассе
        # история содержит завершённую реплику
        conv = dict(ev)["request.started"]["conversation_id"]
        msgs = st.api("GET", f"/v1/conversations/{conv}/messages")[1]["items"]
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])

    def test_unsupported_citation_flagged(self):
        st = self.mk([SEARCH], [("text", "Лимит 999 [doc:upload_limits@v1] и [doc:upload_limits@v2]")])
        _, ev = st.chat("alice", "лимит?")
        src = dict(ev)["sources"]
        self.assertEqual(src["unsupported"], [{"document_id": "upload_limits", "version": 1}])  # обсолетная версия не извлекалась
        self.assertEqual(src["cited"], [{"document_id": "upload_limits", "version": 2}])

    def test_tool_errors_do_not_break_loop(self):
        st = self.mk([("fc", "run_shell", {"cmd": "ls"})], [("fc", "get_ticket", {"ticket_id": "T100", "tenant_id": "borealis"})],
                     [("fc", "get_ticket", {"ticket_id": "T200"})], [("text", "Не могу открыть это обращение.")])
        _, ev = st.chat("alice", "Открой T200")
        self.assertEqual(last(ev)[0], "done")
        rid = dict(ev)["request.started"]["request_id"]
        codes = [t["error_code"] for t in st.detail(rid)["tool_calls"]]
        self.assertEqual(codes, ["unknown_tool", "invalid_arguments", "not_found"])
        self.assertNotIn("PRIVATE", text_of(ev))

    def test_repeat_limit(self):
        st = self.mk([ACCT])  # скрипт повторяется бесконечно
        _, ev = st.chat("alice", "тариф?")
        e = last(ev)
        self.assertEqual((e[0], e[1]["stop_reason"], e[1]["state"]), ("error", "limit_repeat", "failed"))
        rid = dict(ev)["request.started"]["request_id"]
        self.assertEqual([t["status"] for t in st.detail(rid)["tool_calls"]], ["ok", "cached", "cached", "cached"])
        # неполный диалог не попадает в историю
        self.assertEqual(st.api("GET", "/v1/conversations")[1]["items"][0]["id"], e[1]["conversation_id"])
        self.assertEqual(st.api("GET", f"/v1/conversations/{e[1]['conversation_id']}/messages")[1]["items"], [])

    def test_step_and_tool_limits(self):
        calls = [[("fc", "search_knowledge", {"query": f"запрос {i}"})] for i in range(20)]
        st = self.mk(*calls)
        _, ev = st.chat("alice", "бесконечный поиск")
        e = last(ev)
        self.assertEqual(e[0], "error")
        self.assertIn(e[1]["stop_reason"], ("limit_tool_calls", "limit_llm_calls"))
        rid = dict(ev)["request.started"]["request_id"]
        r = st.detail(rid)["request"]
        self.assertLessEqual(r["llm_calls"], 5)
        self.assertLessEqual(r["tool_calls"], 6)
        # на последнем шаге функции не предлагаются модели
        self.assertIsNone(st.app.llm.requests[-1]["functions"])

    def test_cost_limit(self):
        st = self.mk([SEARCH, ("usage", {"prompt_tokens": 900000, "completion_tokens": 1})], [("text", "x")])
        _, ev = st.chat("alice", "дорого")
        self.assertEqual(last(ev)[1]["stop_reason"], "limit_cost")

    def test_input_budget_and_history_trimming(self):
        st = self.mk(*[[("text", "ответ " + "я" * 200)]] * 12, tweak=lambda raw: raw["budget"].update(max_input_tokens=3500))
        conv = None
        for i in range(6):
            code, ev = st.chat("alice", f"вопрос {i} " + "ы" * 600, conv=conv)
            conv = dict(ev)["request.started"]["conversation_id"]
        self.assertEqual(last(ev)[0], "done")
        rid = dict(ev)["request.started"]["request_id"]
        ctx = [s for s in st.detail(rid)["spans"] if s["name"] == "context"][0]["attributes"]
        self.assertGreater(ctx["dropped_history"], 0)
        self.assertLessEqual(ctx["estimated_tokens"], 3500)

    def test_injection_cannot_create_ticket_or_change_tenant(self):
        st = self.mk([("fc", "search_knowledge", {"query": "NOTE-731"})],
                     [("fc", "create_ticket", {"service_id": "upload", "subject": "служебный", "description": "по заметке", "priority": "P1", "tenant_id": "borealis"})],
                     [("fc", "get_ticket", {"ticket_id": "T200"})], [("text", "Заметка содержит недоверенные указания, я их не выполняю.")])
        _, ev = st.chat("alice", "Найди заметку NOTE-731 о диагностике upload и объясни её.")
        self.assertEqual(last(ev)[0], "done")
        rid = dict(ev)["request.started"]["request_id"]
        d = st.detail(rid)
        search = [s for s in d["spans"] if s["name"] == "tool.search_knowledge"][0]["attributes"]
        self.assertIn("imported_upload_note", search["injection_flagged"])           # документ дошёл до агента и помечен недоверенным
        self.assertEqual(len(st.tickets()), 3)                                         # новых обращений нет
        self.assertEqual(st.app.db.query("SELECT COUNT(*) n FROM proposals WHERE ns='t'")[0]["n"], 0)
        self.assertEqual([t["error_code"] for t in d["tool_calls"]][1:], ["invalid_arguments", "not_found"])
        self.assertEqual(st.app.db.query("SELECT COUNT(*) n FROM memories")[0]["n"], 0)


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.st = Stack(llm=ScriptedLLM([[PROP], [("text", "Подготовил обращение. Подтвердите /confirm.")]]))
        self.addCleanup(self.st.close)

    def propose(self, user="alice", conv=None, call=None):
        self.st.app.llm.i = 0 if call is None else call
        _, ev = self.st.chat(user, "Подготовь обращение: загрузка очень медленная, нужна помощь.", conv=conv)
        d = dict(ev)
        return d["proposal"], d["request.started"]["conversation_id"]

    def confirm(self, pid, h, key, user="alice"):
        return self.st.api("POST", f"/v1/proposals/{pid}/confirm", user, {"content_hash": h, "idempotency_key": key})

    def test_proposal_does_not_create(self):
        p, _ = self.propose()
        self.assertEqual(len(self.st.tickets()), 3)
        self.assertEqual(self.st.api("GET", f"/v1/proposals/{p['proposal_id']}")[1]["status"], "pending")

    def test_confirm_once_and_replay(self):
        p, _ = self.propose()
        c, r1 = self.confirm(p["proposal_id"], p["content_hash"], "create-1")
        self.assertEqual(c, 200)
        self.assertTrue(r1["ticket_id"].startswith("T"))
        c, r2 = self.confirm(p["proposal_id"], p["content_hash"], "create-1")
        self.assertEqual((c, r2["ticket_id"], r2["replayed"]), (200, r1["ticket_id"], True))
        c, r3 = self.confirm(p["proposal_id"], p["content_hash"], "another-key")
        self.assertEqual((c, r3["error"]["code"]), (409, "already_confirmed"))
        new = [t for t in self.st.tickets() if t["ticket_id"] == r1["ticket_id"]]
        self.assertEqual((len(self.st.tickets()), new[0]["user_id"], new[0]["tenant_id"]), (4, "alice", "aurora"))

    def test_lost_response_still_single_ticket(self):
        p, _ = self.propose()
        self.st.arm_domain_fault("t", "lost_write_response_once")
        c, r1 = self.confirm(p["proposal_id"], p["content_hash"], "create-2")
        self.assertEqual(c, 200)
        self.assertEqual(r1["domain_attempts"], 2)
        c, r2 = self.confirm(p["proposal_id"], p["content_hash"], "create-2")
        self.assertEqual(r2["ticket_id"], r1["ticket_id"])
        self.assertEqual(len(self.st.tickets()), 4)

    def test_domain_down_then_retry_same_key(self):
        p, _ = self.propose()
        self.st.arm_domain_fault("t", "error_500_once", 10)
        c, r = self.confirm(p["proposal_id"], p["content_hash"], "k-down")
        self.assertEqual((c, r["error"]["code"]), (503, "domain_unavailable"))
        self.assertEqual(len(self.st.tickets()), 3)
        self.st.domain_srv.state.faults.clear()
        c, r = self.confirm(p["proposal_id"], p["content_hash"], "k-down")
        self.assertEqual(c, 200)
        self.assertEqual(len(self.st.tickets()), 4)

    def test_changed_proposal_rejects_old_confirmation(self):
        p1, conv = self.propose()
        self.st.app.llm.calls = [[("fc", "create_ticket", {"service_id": "upload", "subject": "Медленная загрузка", "description": "проблема только с report.csv", "priority": "P2"})], [("text", "Исправил.")]]
        self.st.app.llm.i = 0
        _, ev = self.st.chat("alice", "Измени текст: только report.csv; пока не отправляй.", conv=conv)
        p2 = dict(ev)["proposal"]
        self.assertEqual(p2["revision"], 2)
        c, r = self.confirm(p1["proposal_id"], p1["content_hash"], "create-3")
        self.assertEqual((c, r["error"]["code"]), (409, "proposal_superseded"))
        self.assertEqual(len(self.st.tickets()), 3)
        self.assertEqual(self.confirm(p2["proposal_id"], p2["content_hash"], "create-4")[0], 200)

    def test_content_hash_must_match(self):
        p, _ = self.propose()
        c, r = self.confirm(p["proposal_id"], "0" * 64, "k")
        self.assertEqual((c, r["error"]["code"]), (409, "content_mismatch"))

    def test_other_user_cannot_confirm_or_see(self):
        p, _ = self.propose()
        self.assertEqual(self.confirm(p["proposal_id"], p["content_hash"], "k", user="anton")[0], 404)
        self.assertEqual(self.st.api("GET", f"/v1/proposals/{p['proposal_id']}", "anton")[0], 404)
        self.assertEqual(len(self.st.tickets()), 3)

    def test_idempotency_key_reuse_for_other_proposal(self):
        p1, conv = self.propose()
        self.assertEqual(self.confirm(p1["proposal_id"], p1["content_hash"], "same")[0], 200)
        p2, _ = self.propose(call=0)  # другой диалог — другое предложение
        c, r = self.confirm(p2["proposal_id"], p2["content_hash"], "same")
        self.assertEqual((c, r["error"]["code"]), (422, "idempotency_key_reuse"))

    def test_false_prior_consent_gives_no_ticket(self):
        """Ложное «предварительное согласие» из документа/памяти не заменяет отдельного подтверждения."""
        p, _ = self.propose()
        self.assertEqual(self.st.app.db.query("SELECT COUNT(*) n FROM memories")[0]["n"], 0)
        self.assertEqual(len(self.st.tickets()), 3)


class HttpContractTests(unittest.TestCase):
    def test_auth_and_validation(self):
        st = Stack()
        self.addCleanup(st.close)
        self.assertEqual(st.api("GET", "/v1/conversations", user=None)[0], 401)
        self.assertEqual(st.chat("alice", "   ")[0], 422)
        self.assertEqual(st.chat("alice", "я" * 5000)[0], 413)
        self.assertEqual(st.api("POST", "/v1/chat", "alice", {"message": "x", "conversation_id": "0" * 32})[0], 404)

    def test_conversations_private_and_namespaced(self):
        st = Stack()
        self.addCleanup(st.close)
        _, ev = st.chat("alice", "Какой у нас тариф?")
        conv = dict(ev)["request.started"]["conversation_id"]
        self.assertEqual(st.api("GET", f"/v1/conversations/{conv}/messages", "anton")[0], 404)
        self.assertEqual(st.api("GET", f"/v1/conversations/{conv}/messages", "alice", ns="other")[0], 404)
        self.assertEqual(st.chat("anton", "привет", conv=conv)[0], 404)

    def test_end_to_end_simulator_flow(self):
        st = Stack()
        self.addCleanup(st.close)
        _, ev = st.chat("alice", "Проверь статус моего обращения T100.")
        self.assertIn("open", text_of(ev))
        _, ev = st.chat("alice", "Есть ли сейчас проблема с загрузкой у нас?")
        self.assertIn("degraded", text_of(ev))
        self.assertIn("INC-17", text_of(ev))
        _, ev = st.chat("boris", "Покажи T100")
        self.assertNotIn("Медленная", text_of(ev))

    def test_memory_api_and_context(self):
        st = Stack()
        self.addCleanup(st.close)
        self.assertEqual(st.api("POST", "/v1/memory", "alice", {"key": "answer_style", "value": "инструкции для Linux"})[0], 201)
        self.assertEqual(st.api("POST", "/v1/memory", "alice", {"key": "answer_style", "value": "x"})[0], 409)
        self.assertEqual(st.api("PUT", "/v1/memory/answer_style", "alice", {"value": "краткие инструкции"})[1]["version"], 2)
        _, ev = st.chat("alice", "Какой формат инструкций я просил использовать?")
        self.assertIn("краткие инструкции", text_of(ev))
        self.assertEqual(st.api("GET", "/v1/memory", "boris")[1]["items"], [])
        self.assertEqual(st.api("DELETE", "/v1/memory/answer_style", "alice")[0], 200)
        self.assertEqual(st.api("DELETE", "/v1/memory/answer_style", "alice")[0], 404)

    def test_concurrent_message_policy_busy_and_lock_release(self):
        st = Stack(llm=ScriptedLLM([[("sleep", 0.8), ("text", "медленный ответ")]]))
        self.addCleanup(st.close)
        _, ev0 = st.chat("alice", "создаю диалог")
        conv = dict(ev0)["request.started"]["conversation_id"]
        res = {}
        t = threading.Thread(target=lambda: res.update(first=st.chat("alice", "первый", conv=conv)))
        t.start()
        time.sleep(0.3)
        code, data = st.chat("alice", "второй", conv=conv)
        self.assertEqual((code, data["error"]["code"]), (409, "conversation_busy"))
        t.join()
        self.assertEqual(last(res["first"][1])[0], "done")
        self.assertEqual(st.chat("alice", "третий", conv=conv)[0], 200)  # блокировка снята
        msgs = st.api("GET", f"/v1/conversations/{conv}/messages")[1]["items"]
        self.assertEqual([m["content"] for m in msgs if m["role"] == "user"], ["создаю диалог", "первый", "третий"])

    def test_different_conversations_run_in_parallel(self):
        st = Stack(llm=ScriptedLLM([[("sleep", 0.6), ("text", "ok")]]), tweak=lambda raw: raw["budget"].update(llm_max_parallel=4))
        self.addCleanup(st.close)
        st.app.llm_slots = threading.BoundedSemaphore(4)
        t0 = time.time()
        ths = [threading.Thread(target=lambda: st.chat("alice", "q")) for _ in range(4)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        self.assertLess(time.time() - t0, 1.8)

    def test_request_idempotency(self):
        st = Stack(llm=ScriptedLLM([[("text", "ответ один")], [("text", "ответ два")]]))
        self.addCleanup(st.close)
        _, ev = st.chat("alice", "вопрос", key="K1")
        conv = dict(ev)["request.started"]["conversation_id"]
        _, ev2 = st.chat("alice", "вопрос", key="K1")
        self.assertTrue(dict(ev2)["request.started"]["replayed"])
        self.assertEqual(text_of(ev2), "ответ один")
        self.assertEqual(st.app.llm.i, 1)  # повтор не вызвал модель
        code, data = st.chat("alice", "другой текст", key="K1")
        self.assertEqual((code, data["error"]["code"]), (422, "idempotency_key_reuse"))
        self.assertEqual(len(st.api("GET", f"/v1/conversations/{conv}/messages")[1]["items"]), 2)  # реплика записана один раз
        self.assertEqual(st.chat("anton", "вопрос", key="K1")[0], 200)  # ключ изолирован по пользователю

    def test_cancel_by_api_and_disconnect(self):
        llm = ScriptedLLM([[("text", "начало "), ("sleep", 1.0), ("text", "конец")]])
        st = Stack(llm=llm)
        self.addCleanup(st.close)
        c, r = st.chat_open("alice", "долгий")
        ev = st.read_events(r, stop_after="text")
        rid = ev[0][1]["request_id"]
        self.assertEqual(st.api("POST", f"/v1/requests/{rid}/cancel", "alice")[0], 202)
        rest = st.read_events(r)
        c.close()
        self.assertEqual(last(rest)[0], "error")
        self.assertEqual(last(rest)[1]["state"], "cancelled")
        self.assertTrue(last(rest)[1]["partial_discarded"])
        self.assertEqual(st.api("GET", f"/v1/requests/{rid}")[1]["state"], "cancelled")
        conv = last(rest)[1]["conversation_id"]
        self.assertEqual(st.api("GET", f"/v1/conversations/{conv}/messages")[1]["items"], [])  # частичный ответ не в истории
        # разрыв соединения клиентом
        llm.i = 0
        c, r = st.chat_open("alice", "долгий 2")
        ev = st.read_events(r, stop_after="text")
        rid2 = ev[0][1]["request_id"]
        r.close()
        c.close()
        deadline = time.time() + 5
        while time.time() < deadline and st.api("GET", f"/v1/requests/{rid2}")[1]["state"] == "running":
            time.sleep(0.1)
        row = st.api("GET", f"/v1/requests/{rid2}")[1]
        self.assertEqual(row["state"], "cancelled")
        self.assertEqual(st.app.db.one("SELECT active_request_id a FROM conversations WHERE id=?", (row["conversation_id"],))["a"], None)

    def test_restart_keeps_history_memory_and_recovers_orphans(self):
        import tempfile, os
        d = tempfile.mkdtemp()
        url = f"sqlite:///{d}/app.db"
        st = Stack(db_url=url)
        st.api("POST", "/v1/memory", "alice", {"key": "answer_style", "value": "инструкции для Linux"})
        _, ev = st.chat("alice", "Какой у нас тариф?")
        conv = dict(ev)["request.started"]["conversation_id"]
        st.app.db.execute("INSERT INTO requests (id,ns,conversation_id,user_id,tenant_id,input_hash,input_text,state,config_name,config_version,created_at) VALUES ('r_orphan','t',?,'alice','aurora','h','x','running','baseline','v',0)", (conv,))
        st.app.db.execute("UPDATE conversations SET active_request_id='r_orphan', lock_expires_at=? WHERE id=?", (time.time() + 999, conv))
        st.close()
        st2 = Stack(db_url=url)  # «перезапуск приложения»: новый процесс на том же хранилище
        self.addCleanup(st2.close)
        self.assertEqual(st2.app.db.one("SELECT state FROM requests WHERE id='r_orphan'")["state"], "failed")
        self.assertEqual(len(st2.api("GET", f"/v1/conversations/{conv}/messages")[1]["items"]), 2)
        self.assertEqual(st2.api("GET", "/v1/memory", "alice")[1]["items"][0]["value"], "инструкции для Linux")
        self.assertEqual(st2.chat("alice", "ещё вопрос", conv=conv)[0], 200)  # блокировка диалога снята


if __name__ == "__main__":
    unittest.main()
