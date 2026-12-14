"""Цикл агента: контекст -> вызовы модели (стриминг, повторы, лимиты) -> инструменты -> ответ с источниками.

Лимиты и где они обеспечиваются:
  ДО запроса:        размер сообщения (context.max_user_chars), max_active_requests (допуск), конкурентность к провайдеру (llm_max_parallel),
                     max_output_tokens (параметр генерации), оценка входа (max_input_tokens) перед КАЖДЫМ вызовом модели.
  МЕЖДУ шагами:      max_llm_calls, max_tool_calls, max_repeated_calls, request_deadline_s, max_cost (по usage уже завершённых вызовов).
  ПОСЛЕ ответа:      фактические токены и стоимость провайдера; стоимость — оценка и жёстким денежным лимитом не является
                     (последний вызов может превысить max_cost на свою стоимость)."""
import json
import re
import threading
import time

from .context import build_messages, fit_budget, strip_internal
from .gigachat import LLMError
from .tools import ToolContext, ToolExecutor, tool_schemas
from .util import canonical_json, est_tokens, new_id, now

CITE = re.compile(r"\[doc:([A-Za-z0-9_]+)@v?(\d+)\]")


class ClientGone(Exception):
    pass


class Stop(Exception):
    """Контролируемая остановка: state/stop_reason/сообщение пользователю."""

    def __init__(self, state, reason, message=""):
        super().__init__(reason)
        self.state, self.reason, self.message = state, reason, message


class RunResult:
    def __init__(self):
        self.state, self.stop_reason, self.final_text, self.error = "failed", None, "", None
        self.sources, self.partial_discarded = {"cited": [], "retrieved": [], "unsupported": []}, False
        self.ttft_ms = self.search_ms = self.tools_ms = None
        self.llm_calls = self.llm_retries = self.tool_calls = 0
        self.in_tok = self.out_tok = 0
        self.tokens_estimated = False
        self.cost = 0.0
        self.proposals = []


class Cancel:
    def __init__(self):
        self._e = threading.Event()
        self.reason = None

    def set(self, reason="cancelled"):
        self.reason = self.reason or reason
        self._e.set()

    def is_set(self):
        return self._e.is_set()


class Agent:
    def __init__(self, app):
        self.app = app
        self.executor_cache = {}

    # ------------------------------------------------------------------ вспомогательное
    def _price(self, cfg, model):
        p = cfg.prices["models"].get(model)
        return (p["per_1k"] if p else None)

    def _record_llm(self, rid, step, attempt, cfg, params, status, started, ttft, dur, usage, est, err, snapshot, cost, cost_note):
        self.app.db.execute(
            "INSERT INTO llm_calls (id,request_id,step,attempt,model,prompt_version,params_json,started_at,ttft_ms,duration_ms,status,error,input_tokens,output_tokens,tokens_estimated,cost_est,cost_note,input_snapshot) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (new_id(), rid, step, attempt, cfg["llm"]["model"], cfg.prompt_version, json.dumps(params), started, ttft, dur, status, err,
             (usage or {}).get("in"), (usage or {}).get("out"), 1 if est else 0, cost, cost_note, snapshot))

    # ------------------------------------------------------------------ один вызов модели с повторами
    def _llm_step(self, rq, res, step, messages, functions, emit_text, cancel, deadline, span):
        cfg, app = rq.cfg, self.app
        lcfg, rcfg = cfg["llm"], cfg["retry"]
        params = {"temperature": lcfg["temperature"], "top_p": lcfg["top_p"], "max_tokens": lcfg["max_output_tokens"], "functions": bool(functions)}
        snapshot = json.dumps(app.redactor.obj(strip_internal(messages), 6000), ensure_ascii=False)[:60000]
        for attempt in range(1, rcfg["llm_max_attempts"] + 1):
            if cancel.is_set():
                raise Stop("cancelled", cancel.reason or "cancelled")
            remaining = deadline - time.monotonic()
            if remaining < 1.0:
                raise Stop("failed", "limit_deadline", "Не уложился в отведённое время запроса.")
            queue_wait = min(lcfg["queue_timeout_s"], remaining)
            if not app.llm_slots.acquire(timeout=queue_wait):
                raise Stop("failed", "overloaded", "Сервис перегружен: нет свободного слота к модели. Повторите позже.")
            started, t0, ttft, text_parts, fcall, usage = now(), time.monotonic(), None, [], None, None
            emitted_here = False
            with app.tracer.span(span, "llm.call", step=step, attempt=attempt, model=lcfg["model"], prompt_version=cfg.prompt_version,
                                 params=params, input_snapshot=json.loads(snapshot)) as ls:
                try:
                    req = {"model": lcfg["model"], "messages": strip_internal(messages), "functions": functions,
                           "temperature": lcfg["temperature"], "top_p": lcfg["top_p"], "max_tokens": lcfg["max_output_tokens"]}
                    for kind, val in app.llm.stream(req, timeout=min(lcfg["call_timeout_s"], deadline - time.monotonic()), is_cancelled=cancel.is_set):
                        if kind == "chunk" and ttft is None:
                            ttft = (time.monotonic() - t0) * 1000
                        elif kind == "text":
                            text_parts.append(val)
                            if val:
                                emitted_here = True
                                emit_text(val)
                        elif kind == "function_call":
                            fcall = val
                        elif kind == "usage":
                            usage = {"in": val.get("prompt_tokens"), "out": val.get("completion_tokens")}
                    dur = (time.monotonic() - t0) * 1000
                    est = usage is None or usage["in"] is None
                    if est:
                        usage = {"in": est_tokens(snapshot), "out": est_tokens("".join(text_parts) + (json.dumps(fcall[1]) if fcall else ""))}
                    price = self._price(cfg, lcfg["model"])
                    cost = ((usage["in"] + usage["out"]) / 1000.0 * price) if price is not None else None
                    note = None if price is not None else "нет тарифа для модели в configs/prices.toml"
                    if est:
                        note = ((note + "; ") if note else "") + "токены оценены локально (провайдер не сообщил usage)"
                    self._record_llm(rq.request_id, step, attempt, cfg, params, "ok", started, ttft, dur, usage, est, None, snapshot, cost, note)
                    ls.set(status="ok", ttft_ms=ttft, duration_ms=dur, input_tokens=usage["in"], output_tokens=usage["out"], tokens_estimated=est, cost_est=cost,
                           cost_currency=cfg.prices["currency"], cost_note=note, finish="function_call" if fcall else "stop")
                    res.llm_calls += 1
                    res.in_tok += usage["in"]
                    res.out_tok += usage["out"]
                    res.tokens_estimated = res.tokens_estimated or est
                    res.cost += cost or 0.0
                    return "".join(text_parts), fcall
                except LLMError as e:
                    dur = (time.monotonic() - t0) * 1000
                    ls.error(e)
                    ls.set(status="error", error_kind=e.kind, retry_after=e.retry_after, ttft_ms=ttft, duration_ms=dur, emitted_text=emitted_here)
                    self._record_llm(rq.request_id, step, attempt, cfg, params, "error", started, ttft, dur, None, False, f"{e.kind}: {e.message}"[:300], snapshot, None, "стоимость неизвестна: вызов завершился ошибкой")
                    res.llm_calls += 1
                    if e.kind == "cancelled":
                        raise Stop("cancelled", cancel.reason or "cancelled")
                    # частично выданный ответ не склеиваем с новой генерацией: ошибка после первого текста — без повтора
                    if emitted_here:
                        res.partial_discarded = True
                        raise Stop("failed", f"llm_error:{e.kind}", "Генерация прервана после начала ответа. Незавершённый текст нужно отбросить; повторите запрос.")
                    if not e.retryable or attempt >= rcfg["llm_max_attempts"]:
                        raise Stop("failed", f"llm_error:{e.kind}", "Модель сейчас недоступна. Повторите запрос позже.")
                    res.llm_retries += 1
                    wait = max(e.retry_after or 0.0, min(rcfg["backoff_max_s"], rcfg["backoff_base_s"] * (2 ** (attempt - 1))))
                    if time.monotonic() + wait >= deadline:
                        raise Stop("failed", f"llm_error:{e.kind}", "Модель недоступна, срок запроса исчерпан.")
                    ls.set(will_retry_in_s=wait)
                finally:
                    app.llm_slots.release()
            end = time.monotonic() + wait
            while time.monotonic() < end:  # ожидание с проверкой отмены
                if cancel.is_set():
                    raise Stop("cancelled", cancel.reason or "cancelled")
                time.sleep(min(0.1, max(0.0, end - time.monotonic())))
        raise Stop("failed", "llm_error:unknown")

    # ------------------------------------------------------------------ основной цикл
    def run(self, rq, emit, cancel) -> RunResult:
        app, cfg = self.app, rq.cfg
        b = cfg["budget"]
        res = RunResult()
        started = time.monotonic()
        deadline = started + b["request_deadline_s"]
        root = rq.root_span
        first_text = {"t": None}

        def emit_text(delta):
            if first_text["t"] is None and delta.strip():
                first_text["t"] = time.monotonic()
                res.ttft_ms = (first_text["t"] - rq.accepted_at) * 1000
            emit("text", {"delta": delta})

        def guarded_emit(ev, data):
            try:
                emit(ev, data)
            except (BrokenPipeError, ConnectionError, OSError):
                raise ClientGone()

        def emit_text_guarded(delta):
            try:
                emit_text(delta)
            except (BrokenPipeError, ConnectionError, OSError):
                raise ClientGone()

        ctx = ToolContext(ns=rq.ns, user_id=rq.user_id, tenant_id=rq.tenant_id, role=rq.role, token=rq.token, request_id=rq.request_id, conversation_id=rq.conversation_id)
        executor = ToolExecutor(app, cfg)
        functions = tool_schemas()
        try:
            guarded_emit("status", {"stage": "context", "message": "загружаю историю и память"})
            with app.tracer.span(root, "history") as hs:
                history = app.load_history(rq.conversation_id)
                hs.set(messages=len(history))
            with app.tracer.span(root, "memory") as ms:
                try:
                    mem_items, mtrace = app.memory.retrieve(rq.ns, rq.user_id, rq.user_text, cfg["memory"]["top_k"])
                except Exception as e:  # память — вспомогательная; сбой не должен ронять запрос
                    mem_items, mtrace = [], {"degraded": f"{type(e).__name__}: {e}"}
                ms.set(items=[{"key": i["key"], "version": i["version"]} for i in mem_items], **mtrace)
            messages = build_messages(cfg.prompt_text, mem_items, history, rq.user_text, cfg)
            seen, repeats, cache = set(), 0, {}
            retrieved = {}
            step = 0
            while True:
                step += 1
                if cancel.is_set():
                    raise Stop("cancelled", cancel.reason or "cancelled")
                if time.monotonic() > deadline:
                    raise Stop("failed", "limit_deadline", "Не уложился в отведённое время запроса.")
                if res.llm_calls >= b["max_llm_calls"]:
                    raise Stop("failed", "limit_llm_calls", "Достигнут лимит обращений к модели для одного запроса.")
                if res.cost > b["max_cost"]:
                    raise Stop("failed", "limit_cost", "Достигнут оценочный лимит стоимости запроса.")
                last_call = res.llm_calls >= b["max_llm_calls"] - 1 or res.tool_calls >= b["max_tool_calls"]
                fns = None if last_call else functions
                if last_call and not any(m.get("_kind") == "limit_hint" for m in messages):
                    messages.append({"role": "system", "content": "Лимит вызовов инструментов исчерпан. Ответь пользователю по уже полученным данным; если их недостаточно — скажи об этом.", "_kind": "limit_hint"})
                messages, info = fit_budget(messages, fns, b["max_input_tokens"])
                with app.tracer.span(root, "context", step=step) as cs:
                    cs.set(**info, composition=[m.get("_kind", m["role"]) for m in messages], retrieved_chunks=sorted(f"{d}@v{v}" for d, v in retrieved))
                if not info["ok"]:
                    raise Stop("failed", "limit_input_budget", "Контекст не помещается в бюджет входа.")
                guarded_emit("status", {"stage": "thinking", "step": step})
                text, fcall = self._llm_step(rq, res, step, messages, fns, emit_text_guarded, cancel, deadline, root)
                if fcall is None:
                    if not text.strip():
                        raise Stop("failed", "empty_response", "Модель вернула пустой ответ.")
                    res.final_text = text
                    break
                name, args = fcall
                if fns is None:  # на финальном шаге инструменты отключены: вызов не исполняется
                    raise Stop("failed", "limit_tool_calls", "Достигнут лимит шагов: модель продолжала вызывать инструменты вместо ответа.")
                if text:  # текст перед вызовом функции уже показан пользователю и входит в итоговый ответ
                    res.final_text += text
                if res.tool_calls >= b["max_tool_calls"]:
                    raise Stop("failed", "limit_tool_calls", "Достигнут лимит вызовов инструментов.")
                key = canonical_json([name, args])
                res.tool_calls += 1
                tool_id, t_start = new_id(), now()
                guarded_emit("tool.call", {"name": name, "arguments": app.redactor.obj(args)})
                if name == "search_knowledge":
                    guarded_emit("status", {"stage": "search_started", "message": "ищу в базе знаний"})  # служебное событие, не начало ответа
                with app.tracer.span(root, f"tool.{name}", step=step, arguments=app.redactor.obj(args)) as ts:
                    if key in seen:
                        repeats += 1
                        payload, meta = cache[key], {"status": "cached", "error_code": None, "duration_ms": 0.0, "extra": {}}
                        payload = {**payload, "note": "повторный вызов с теми же аргументами; результат из кэша"} if isinstance(payload, dict) else payload
                        ts.set(cached=True, repeat_count=repeats)
                        if repeats > b["max_repeated_calls"]:
                            ts.set(stopped="limit_repeat")
                            self._journal(rq, step, name, args, meta, payload, t_start)
                            raise Stop("failed", "limit_repeat", "Остановлено: модель повторяет один и тот же вызов инструмента.")
                    else:
                        payload, meta = executor.execute(name, args, ctx, ts, rq.domain)
                        seen.add(key)
                        cache[key] = payload
                    ts.set(status=meta["status"], error_code=meta["error_code"], duration_ms=meta["duration_ms"],
                           result=app.redactor.obj(payload, 3000))
                    if meta["status"] == "error":
                        ts.error(meta["error_code"])
                self._journal(rq, step, name, args, meta, payload, t_start)
                res.tools_ms = (res.tools_ms or 0) + meta["duration_ms"]
                if name == "search_knowledge":
                    res.search_ms = (res.search_ms or 0) + meta["duration_ms"]
                    if isinstance(payload, dict):
                        for r in payload.get("results", []):
                            retrieved[(r["document_id"], r["version"])] = r["title"]
                if name == "create_ticket" and meta["status"] == "ok":
                    prop = meta["extra"]["proposal"]
                    res.proposals.append(prop)
                    guarded_emit("proposal", {**prop, "confirm": {"endpoint": f"/v1/proposals/{prop['proposal_id']}/confirm", "body": {"content_hash": prop["content_hash"], "idempotency_key": "<ключ клиента>"}}})
                guarded_emit("tool.result", {"name": name, "status": meta["status"], "error_code": meta["error_code"]})
                content = json.dumps(payload, ensure_ascii=False)
                cap = cfg["context"]["tool_result_max_chars"]
                if len(content) > cap:
                    content = content[:cap] + "…[результат усечён]"
                messages.append({"role": "assistant", "content": "", "function_call": {"name": name, "arguments": args}, "_kind": "tool"})
                messages.append({"role": "function", "name": name, "content": content, "_kind": "tool"})
            # ---- итог
            cited = sorted({(d, int(v)) for d, v in CITE.findall(res.final_text)})
            ok = [c for c in cited if c in retrieved]
            res.sources = {"cited": [{"document_id": d, "version": v} for d, v in ok],
                           "unsupported": [{"document_id": d, "version": v} for d, v in cited if (d, v) not in retrieved],
                           "retrieved": [{"document_id": d, "version": v} for (d, v) in sorted(retrieved)]}
            if retrieved or cited:
                guarded_emit("sources", res.sources)
            res.state, res.stop_reason = "completed", "answer"
        except ClientGone:
            res.state, res.stop_reason = "cancelled", "client_disconnect"
            res.partial_discarded = res.ttft_ms is not None
        except Stop as s:
            res.state, res.stop_reason, res.error = s.state, s.reason, s.message or s.reason
            if s.state in ("cancelled", "failed") and res.ttft_ms is not None:
                res.partial_discarded = True  # пользователь уже видел часть текста: она не является завершённой репликой
        except Exception as e:  # непредвиденная ошибка — состояние «завершён с ошибкой», трасса сохраняется
            res.state, res.stop_reason, res.error = "failed", "internal_error", f"{type(e).__name__}: {e}"
            root.error(res.error)
        res.sources.setdefault("retrieved", [])
        return res

    def _journal(self, rq, step, name, args, meta, payload, t_start):
        summary = json.dumps(self.app.redactor.obj(payload, 500), ensure_ascii=False)[:600]
        self.app.db.execute("INSERT INTO tool_calls (id,request_id,step,name,args_json,status,error_code,result_summary,duration_ms,started_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (new_id(), rq.request_id, step, name, json.dumps(self.app.redactor.obj(args), ensure_ascii=False), meta["status"], meta["error_code"], summary, meta["duration_ms"], t_start))
