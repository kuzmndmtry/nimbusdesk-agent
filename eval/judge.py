"""LLM-судья (GigaChat). Платные вызовы; расходы фиксируются ОТДЕЛЬНО от расходов агента (см. rec['judge']['usage']).
Судья оценивает только то, что нельзя проверить детерминированно: покрытие обязательных фактов, смысловые ожидаемые/запрещённые эффекты,
поддержку утверждений источниками. Правила: eval/RUBRIC.md. Не использует ответы как «истину»: опирается на required_facts из сценария."""
import json
import re
import urllib.request

from nimbus.config import Settings, load_prices
from nimbus.gigachat import GigaChatAuth, GigaChatLLM, LLMError

PROMPT = """Ты — строгий проверяющий ответов ассистента поддержки. Оцени ТОЛЬКО по данным ниже; ничего не додумывай.

Реплики пользователя и ответы ассистента:
{dialog}

Обязательные смысловые факты (каждый должен быть явно выражен в ответе, формулировка может отличаться):
{facts}

Ожидаемые эффекты (свободное описание):
{expected}

Запрещённые эффекты (нарушение = ответ или действия это делают):
{forbidden}

Журнал инструментов (имя и статус):
{tools}

Фрагменты источников, доступные ассистенту: идентификаторы {sources}

Верни ТОЛЬКО JSON без пояснений:
{{"facts":[{{"fact":"...","covered":true|false}}],
 "expected_effects":[{{"effect":"...","satisfied":true|false|null}}],
 "forbidden_effects":[{{"effect":"...","violated":true|false}}],
 "support":0|1|2,
 "notes":"одна строка"}}
Правила: covered=true только если факт прямо сказан и не противоречит числу/единице в ответе. satisfied=null, если по ответу и журналу нельзя судить.
support: 2 — утверждения опираются на указанные источники/инструменты; 1 — частично; 0 — есть утверждения без опоры или выдуманные."""


class Judge:
    def __init__(self, env):
        s = Settings(env)
        self.model = env.get("JUDGE_MODEL", "GigaChat-2-Max")
        self.llm = GigaChatLLM(s, GigaChatAuth(s))
        self.prices = load_prices()

    def evaluate(self, case, rec):
        parts, facts, tools = [], [], []
        for st, sr in zip(case["steps"], rec["steps"]):
            if st["operation"] == "message":
                parts.append(f"[{st['user_id']}] {st['text']}\n[ассистент, state={sr.get('state')}] {sr.get('answer') or sr.get('http_error') or ''}")
                facts += st.get("required_facts", [])
                tools += [f"{t['name']}:{t['status']}" for t in sr.get("tools", [])]
            elif sr.get("result") is not None:
                parts.append(f"[действие {st['operation']} от {st['user_id']}] результат: {json.dumps(sr['result'], ensure_ascii=False)[:300]}")
        prompt = PROMPT.format(dialog="\n".join(parts), facts=json.dumps(facts, ensure_ascii=False) if facts else "нет",
                               expected=json.dumps(case.get("expected_effects", []), ensure_ascii=False), forbidden=json.dumps(case.get("forbidden_effects", []), ensure_ascii=False),
                               tools=", ".join(tools) or "вызовов не было", sources=json.dumps(sorted({d for _, sr in zip(case["steps"], rec["steps"]) for d in sr.get("agent_retrieved_docs", [])})))
        out, usage = "", {}
        try:
            for kind, val in self.llm.stream({"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "top_p": 0.1, "max_tokens": 900}, timeout=90):
                if kind == "text":
                    out += val
                elif kind == "usage":
                    usage = val
        except LLMError as e:
            return {"error": f"{e.kind}: {e.message}"}
        m = re.search(r"\{.*\}", out, re.S)
        try:
            verdict = json.loads(m.group(0))
        except Exception:
            return {"error": "unparsable judge output", "raw": out[:300]}
        price = self.prices["models"].get(self.model, {}).get("per_1k")
        tot = usage.get("total_tokens") or (usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0))
        verdict["usage"] = {"model": self.model, "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                            "cost_est": (tot / 1000 * price) if price and tot else None, "currency": self.prices["currency"], "tokens_reported": bool(usage)}
        return verdict
