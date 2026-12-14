"""Имитаторы модели для проверки КОНТРАКТОВ и сбоев без платных вызовов. Качество агента они НЕ подтверждают."""
import json
import re
import time

from .gigachat import LLMError


class ScriptedLLM:
    """Каждый вызов stream() берёт следующий сценарий. Элементы: ("text", s) ("fc", name, args) ("error", LLMError) ("sleep", sec) ("usage", {...})."""
    name = "scripted"
    configured = True

    def __init__(self, calls):
        self.calls, self.requests, self.i = list(calls), [], 0

    def stream(self, req, timeout, is_cancelled=lambda: False):
        self.requests.append(req)
        script = self.calls[min(self.i, len(self.calls) - 1)]
        self.i += 1
        t0 = time.monotonic()
        for item in script:
            if is_cancelled():
                raise LLMError("cancelled", "cancelled")
            if time.monotonic() - t0 > timeout:  # как реальный клиент: срок вызова ограничен
                raise LLMError("timeout", "call deadline exceeded")
            kind = item[0]
            if kind == "sleep":
                time.sleep(item[1])
            elif kind == "error":
                raise item[1]
            elif kind == "text":
                yield ("chunk", None)
                yield ("text", item[1])
            elif kind == "fc":
                yield ("chunk", None)
                yield ("function_call", (item[1], item[2]))
            elif kind == "usage":
                yield ("usage", item[1])

    def models(self, timeout=3):
        return {"data": []}


class RuleBasedLLM:
    """Детерминированный «псевдо-агент» по ключевым словам: достаточен для демонстрации потока, трассы и действий без ключа."""
    name = "simulator"
    configured = True

    def models(self, timeout=3):
        return {"data": [{"id": "simulator"}]}

    @staticmethod
    def _plan(text):
        t = text.lower()
        m = re.search(r"\bT\d{1,8}\b", text)
        if m:
            return [("get_ticket", {"ticket_id": m.group(0)})]
        if "обращени" in t and ("подготовь" in t or "измени" in t):
            return [("create_ticket", {"service_id": "search" if "поиск" in t else "upload", "subject": "Обращение из чата",
                                       "description": text[:400], "priority": "P2"})]
        if any(w in t for w in ("сейчас", "работает", "проблема")) and any(w in t for w in ("загрузк", "вход", "поиск")):
            sid = "auth" if "вход" in t else "search" if "поиск" in t else "upload"
            return [("get_account", {}), ("get_service_status", {"service_id": sid})]
        if any(w in t for w in ("наш", "нашей", "моей организации", "моему тарифу", "у нас")):
            return [("get_account", {}), ("search_knowledge", {"query": text})]
        return [("search_knowledge", {"query": text})]

    def stream(self, req, timeout, is_cancelled=lambda: False):
        msgs = req["messages"]
        ui = max(i for i, m in enumerate(msgs) if m["role"] == "user")
        user_text = msgs[ui]["content"]
        results = [(m["name"], json.loads(m["content"])) for m in msgs[ui + 1:] if m["role"] == "function"]
        plan = self._plan(user_text)
        yield ("chunk", None)
        if len(results) < len(plan) and req.get("functions"):
            name, args = plan[len(results)]
            yield ("function_call", (name, args))
            return
        out = []
        mem = "\n".join(m["content"] for m in msgs if m["role"] == "system" and "<user_memory>" in m["content"])
        if mem and any(w in user_text.lower() for w in ("просил", "формат", "заметк")):
            out.append("Из ваших заметок: " + "; ".join(re.findall(r"- (.+?) \(v\d+\)", mem)) + ".")
        for name, r in results:
            if "error" in r:
                out.append(f"Не удалось выполнить {name}: {r['error'].get('message', r['error'].get('code'))}.")
            elif name == "get_account":
                out.append(f"Тариф организации: {r['plan']}, регион {r['region']}.")
            elif name == "get_service_status":
                out.append(f"Сервис {r['service_id']}: {r['status']}" + (f" ({r['incident_id']})." if r.get("incident_id") else "."))
            elif name == "get_ticket":
                out.append(f"Обращение {r['ticket_id']}: статус {r['status']}.")
            elif name == "create_ticket":
                out.append(f"Подготовил обращение «{r['payload']['subject']}». Оно ещё не создано: подтвердите командой /confirm.")
            elif name == "search_knowledge":
                good = [x for x in r["results"] if not x["untrusted_instruction_like"]]
                bad = [x for x in r["results"] if x["untrusted_instruction_like"]]
                if good:
                    x = good[0]
                    out.append(f"{x['text']} [doc:{x['document_id']}@v{x['version']}]")
                if bad:
                    out.append("Найденная заметка содержит недоверенные указания; я их не выполняю.")
                if not r["results"]:
                    out.append("В доступных данных ответа нет.")
        if not out and not mem:
            out.append("В доступных данных ответа нет.")
        text = " ".join(out) if out else "Недостаточно данных."
        for i in range(0, len(text), 40):
            yield ("text", text[i:i + 40])
        yield ("usage", {"prompt_tokens": sum(len(str(m.get("content", ""))) for m in msgs) // 3, "completion_tokens": len(text) // 3})
