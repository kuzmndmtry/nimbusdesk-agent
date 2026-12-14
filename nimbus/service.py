"""Прикладной слой: аутентификация, допуск, диалоги, идемпотентность запросов, подтверждение обращений, память, здоровье."""
import json
import threading
import time

from .agent import Agent, Cancel, RunResult
from .domain_client import DomainClient, DomainError
from .gigachat import LLMError
from .memory import MemoryError_, MemoryService
from .tools import schema_fingerprint
from .tracing import Tracer
from .util import Redactor, canonical_json, new_id, now, sha256


class ApiError(Exception):
    def __init__(self, status, code, message="", headers=None, extra=None):
        super().__init__(f"{code}: {message}")
        self.status, self.code, self.message, self.headers, self.extra = status, code, message, headers or {}, extra or {}


class Identity:
    def __init__(self, user_id, tenant_id, role, token):
        self.user_id, self.tenant_id, self.role, self.token = user_id, tenant_id, role, token


class Prepared:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class App:
    def __init__(self, settings, db, vstore, embedder, index, llm, configs, domain, redactor=None, exporter=None):
        self.s, self.db, self.vs, self.emb, self.index, self.llm = settings, db, vstore, embedder, index, llm
        self.configs, self.domain = configs, domain
        self.redactor = redactor or Redactor.from_env()
        self.tracer = Tracer(db, self.redactor, exporter)
        self.faults, self._faults_lock = {}, threading.Lock()
        self.memory = MemoryService(db, vstore, embedder, self.fault_active)
        self.agent = Agent(self)
        self.identities = settings.identities()
        self.active = {}  # request_id -> (user_id, Cancel)
        self._active_lock = threading.Lock()
        base = configs[settings.active_config]
        self.active_name = settings.active_config
        self.llm_slots = threading.BoundedSemaphore(base["budget"]["llm_max_parallel"])
        self.admission = threading.BoundedSemaphore(base["budget"]["max_active_requests"])
        self._llm_health = (0.0, None)
        self._versions, self._vt = {}, 0.0
        self.recover_orphans()

    @property
    def versions(self):
        """Фактическая версия конфигурации = хэш(конфиг, текст подсказки, схемы инструментов, эмбеддер, корпус/индекс, backend модели). Кэш 5 с."""
        t = time.time()
        if t - self._vt > 5 or not self._versions:
            self.index.refresh_corpus_version()
            self._versions = {n: c.fingerprint({"tools": schema_fingerprint(), "index": self.index.index_name, "embedder": self.emb.id, "llm": self.llm.name,
                                                "corpus": self.index.corpus_version}) for n, c in self.configs.items()}
            self._vt = t
        return self._versions

    # ------------------------------------------------------------------ служебное
    def fault_active(self, ns, name):
        with self._faults_lock:
            return name in self.faults.get(ns, set())

    def arm_fault(self, ns, name):
        with self._faults_lock:
            self.faults.setdefault(ns, set()).add(name)

    def clear_faults(self, ns):
        with self._faults_lock:
            self.faults.pop(ns, None)

    def recover_orphans(self):
        """После перезапуска: незавершённые запросы помечаются ошибкой, блокировки диалогов снимаются, неполные ответы в историю не попадают."""
        n = self.db.execute("UPDATE requests SET state='failed', stop_reason='orphaned_by_restart', finished_at=? WHERE state='running'", (now(),))
        self.db.execute("UPDATE conversations SET active_request_id=NULL, lock_expires_at=NULL WHERE active_request_id IS NOT NULL")
        return n

    def authenticate(self, token) -> Identity:
        user = self.s.tokens.get(token or "")
        ident = self.identities.get(user) if user else None
        if not ident:
            raise ApiError(401, "unauthorized", "неверный или отсутствующий токен")
        return Identity(ident["user_id"], ident["tenant_id"], ident["role"], token)

    def pick_config(self, name):
        if name and self.s.allow_test_overrides and name in self.configs:
            return self.configs[name], name
        return self.configs[self.active_name], self.active_name

    def load_history(self, conversation_id):
        return self.db.query("SELECT role, content FROM messages WHERE conversation_id=? ORDER BY seq", (conversation_id,))

    # ------------------------------------------------------------------ диалоги
    def list_conversations(self, ident, ns):
        return self.db.query("SELECT id, created_at, updated_at FROM conversations WHERE ns=? AND user_id=? ORDER BY updated_at DESC LIMIT 50", (ns, ident.user_id))

    def get_messages(self, ident, ns, conv_id):
        c = self.db.one("SELECT id FROM conversations WHERE id=? AND ns=? AND user_id=?", (conv_id, ns, ident.user_id))
        if not c:
            raise ApiError(404, "conversation_not_found", "диалог не найден")
        return self.db.query("SELECT seq, role, content, request_id, created_at FROM messages WHERE conversation_id=? ORDER BY seq", (conv_id,))

    # ------------------------------------------------------------------ приём запроса чата
    def prepare_chat(self, ident, body, ns, cfg_name=None, header_key=None) -> Prepared:
        t_accept = time.monotonic()
        text = body.get("message")
        cfg, cname = self.pick_config(cfg_name)
        if not isinstance(text, str) or not text.strip():
            raise ApiError(422, "invalid_message", "message: непустая строка")
        if len(text) > cfg["context"]["max_user_chars"]:
            raise ApiError(413, "message_too_large", f"не более {cfg['context']['max_user_chars']} символов")
        conv_id, key = body.get("conversation_id"), body.get("idempotency_key") or header_key
        if key is not None and (not isinstance(key, str) or not 1 <= len(key) <= 128):
            raise ApiError(422, "invalid_idempotency_key", "1–128 символов")
        input_hash = sha256(canonical_json({"m": text, "c": conv_id or ""}))
        attempt = 1
        if conv_id:
            conv = self.db.one("SELECT * FROM conversations WHERE id=? AND ns=? AND user_id=?", (conv_id, ns, ident.user_id))
            if not conv:
                raise ApiError(404, "conversation_not_found", "диалог не найден")
        # --- идемпотентность запроса: область уникальности (ns, user_id, key)
        reuse_row = None
        if key:
            ex = self.db.one("SELECT * FROM requests WHERE ns=? AND user_id=? AND idempotency_key=?", (ns, ident.user_id, key))
            if ex:
                if ex["input_hash"] != input_hash:
                    raise ApiError(422, "idempotency_key_reuse", "этот ключ уже использован с другим содержимым")
                if ex["state"] == "completed":
                    return Prepared(kind="replay", row=ex, ident=ident, ns=ns)
                if ex["state"] == "running":
                    raise ApiError(409, "request_in_progress", "запрос с этим ключом ещё выполняется", extra={"request_id": ex["id"]})
                # failed / cancelled: новая попытка с полной новой генерацией (старый частичный ответ отброшен)
                reuse_row, attempt, conv_id = ex, ex["attempt"] + 1, ex["conversation_id"]
        # --- допуск
        b = cfg["budget"]
        if not self.admission.acquire(timeout=b["admission_wait_s"]):
            raise ApiError(429, "overloaded", "слишком много одновременных запросов", headers={"Retry-After": "5"})
        locked = False
        try:
            if not conv_id:
                conv_id = new_id()
                self.db.execute("INSERT INTO conversations (id,ns,user_id,tenant_id,created_at,updated_at) VALUES (?,?,?,?,?,?)", (conv_id, ns, ident.user_id, ident.tenant_id, now(), now()))
            rid = (reuse_row["id"] if reuse_row else new_id())
            # --- политика параллельных сообщений одного диалога: второй запрос отклоняется (409); блокировка с арендой на случай падения процесса
            got = self.db.execute("UPDATE conversations SET active_request_id=?, lock_expires_at=? WHERE id=? AND (active_request_id IS NULL OR lock_expires_at < ?)",
                                  (rid, now() + b["request_deadline_s"] + 30, conv_id, now()))
            if not got:
                raise ApiError(409, "conversation_busy", "в этом диалоге уже выполняется запрос; дождитесь завершения", extra={"conversation_id": conv_id})
            locked = True
            if reuse_row:
                self.db.execute("""UPDATE requests SET state='running', stop_reason=NULL, attempt=?, config_name=?, config_version=?, created_at=?, finished_at=NULL, ttft_ms=NULL, total_ms=NULL,
                                   llm_calls=0, llm_retries=0, tool_calls=0, input_tokens=0, output_tokens=0, tokens_estimated=0, cost_est=0, search_ms=NULL, tools_ms=NULL,
                                   partial_discarded=0, error=NULL, final_text=NULL, sources_json=NULL WHERE id=?""", (attempt, cname, self.versions[cname], now(), rid))
            else:
                self.db.execute("INSERT INTO requests (id,ns,conversation_id,user_id,tenant_id,idempotency_key,input_hash,input_text,attempt,state,config_name,config_version,created_at,cost_currency) VALUES (?,?,?,?,?,?,?,?,?,'running',?,?,?,?)",
                                (rid, ns, conv_id, ident.user_id, ident.tenant_id, key, input_hash, text, attempt, cname, self.versions[cname], now(), cfg.prices["currency"]))
        except BaseException:
            if locked:
                self._unlock(conv_id, rid)
            self.admission.release()
            raise
        return Prepared(kind="run", request_id=rid, conversation_id=conv_id, ident=ident, ns=ns, cfg=cfg, cfg_name=cname, text=text, attempt=attempt, accepted_at=t_accept, key=key)

    def _unlock(self, conv_id, rid):
        self.db.execute("UPDATE conversations SET active_request_id=NULL, lock_expires_at=NULL WHERE id=? AND active_request_id=?", (conv_id, rid))

    # ------------------------------------------------------------------ выполнение
    def run_prepared(self, prep: Prepared, emit, cancel: Cancel):
        if prep.kind == "replay":
            r = prep.row
            emit("request.started", {"request_id": r["id"], "conversation_id": r["conversation_id"], "replayed": True, "config_version": r["config_version"]})
            emit("text", {"delta": r["final_text"] or ""})
            if r["sources_json"]:
                emit("sources", json.loads(r["sources_json"]))
            emit("done", {"request_id": r["id"], "state": "completed", "stop_reason": r["stop_reason"], "replayed": True})
            return
        rid = prep.request_id
        with self._active_lock:
            self.active[rid] = (prep.ident.user_id, cancel)
        cfg = prep.cfg
        root = self.tracer.root(rid, "request", request_id=rid, conversation_id=prep.conversation_id, ns=prep.ns, user_id=prep.ident.user_id,
                                tenant_id=prep.ident.tenant_id, role=prep.ident.role, config=prep.cfg_name, config_version=self.versions[prep.cfg_name],
                                prompt_version=cfg.prompt_version, model=cfg["llm"]["model"], llm_backend=self.llm.name, index_version=self.index.index_version,
                                attempt=prep.attempt, idempotency_key=prep.key)
        prep.root_span, prep.request_id = root, rid
        prep.user_id, prep.tenant_id, prep.role, prep.token = prep.ident.user_id, prep.ident.tenant_id, prep.ident.role, prep.ident.token
        prep.user_text = prep.text
        prep.domain = self.domain.with_ns(prep.ns)
        res = RunResult()
        try:
            emit("request.started", {"request_id": rid, "conversation_id": prep.conversation_id, "config": prep.cfg_name,
                                     "config_version": self.versions[prep.cfg_name], "attempt": prep.attempt})
            res = self.agent.run(prep, emit, cancel)
        finally:
            total_ms = (time.monotonic() - prep.accepted_at) * 1000
            try:
                self._finalize(prep, res, total_ms)
            finally:
                self._unlock(prep.conversation_id, rid)
                self.admission.release()
                with self._active_lock:
                    self.active.pop(rid, None)
            root.set(state=res.state, stop_reason=res.stop_reason, ttft_ms=res.ttft_ms, total_ms=total_ms, llm_calls=res.llm_calls, llm_retries=res.llm_retries,
                     tool_calls=res.tool_calls, input_tokens=res.in_tok, output_tokens=res.out_tok, tokens_estimated=res.tokens_estimated, cost_est=res.cost,
                     cost_currency=cfg.prices["currency"], partial_discarded=res.partial_discarded)
            if res.state != "completed":
                root.error(res.stop_reason)
            root.end()
        done = {"request_id": rid, "state": res.state, "stop_reason": res.stop_reason, "conversation_id": prep.conversation_id,
                "usage": {"llm_calls": res.llm_calls, "tool_calls": res.tool_calls, "input_tokens": res.in_tok, "output_tokens": res.out_tok,
                          "tokens_estimated": res.tokens_estimated, "cost_est": round(res.cost, 5), "currency": cfg.prices["currency"]},
                "ttft_ms": res.ttft_ms, "total_ms": round(total_ms, 1)}
        try:
            if res.state == "completed":
                emit("done", done)
            else:
                emit("error", {**done, "message": res.error, "partial_discarded": res.partial_discarded})
        except (BrokenPipeError, ConnectionError, OSError):
            pass

    def _finalize(self, prep, res, total_ms):
        """Единая фиксация результата. В историю попадает ТОЛЬКО завершённая реплика (user+assistant в одной транзакции)."""
        rid = prep.request_id
        with self.db.tx() as tx:
            if res.state == "completed":
                seq = tx.one("SELECT COALESCE(MAX(seq),0) AS s FROM messages WHERE conversation_id=?", (prep.conversation_id,))["s"]
                tx.execute("INSERT INTO messages (id,ns,conversation_id,seq,role,content,request_id,created_at) VALUES (?,?,?,?,?,?,?,?)", (new_id(), prep.ns, prep.conversation_id, seq + 1, "user", prep.text, rid, now()))
                tx.execute("INSERT INTO messages (id,ns,conversation_id,seq,role,content,request_id,created_at) VALUES (?,?,?,?,?,?,?,?)", (new_id(), prep.ns, prep.conversation_id, seq + 2, "assistant", res.final_text, rid, now()))
                tx.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now(), prep.conversation_id))
            tx.execute("""UPDATE requests SET state=?, stop_reason=?, finished_at=?, ttft_ms=?, total_ms=?, llm_calls=?, llm_retries=?, tool_calls=?, input_tokens=?, output_tokens=?, tokens_estimated=?, cost_est=?,
                          search_ms=?, tools_ms=?, partial_discarded=?, error=?, final_text=?, sources_json=? WHERE id=?""",
                       (res.state, res.stop_reason, now(), res.ttft_ms, total_ms, res.llm_calls, res.llm_retries, res.tool_calls, res.in_tok, res.out_tok, 1 if res.tokens_estimated else 0, res.cost,
                        res.search_ms, res.tools_ms, 1 if res.partial_discarded else 0, res.error, res.final_text if res.state == "completed" else None,
                        json.dumps(res.sources, ensure_ascii=False) if res.state == "completed" else None, rid))

    # ------------------------------------------------------------------ запросы
    def get_request(self, ident, ns, rid):
        r = self.db.one("SELECT * FROM requests WHERE id=? AND ns=? AND user_id=?", (rid, ns, ident.user_id))
        if not r:
            raise ApiError(404, "request_not_found", "запрос не найден")
        return {k: r[k] for k in ("id", "conversation_id", "state", "stop_reason", "config_name", "config_version", "attempt", "ttft_ms", "total_ms", "llm_calls", "llm_retries", "tool_calls",
                                  "input_tokens", "output_tokens", "tokens_estimated", "cost_est", "cost_currency", "partial_discarded", "error")}

    def cancel_request(self, ident, ns, rid):
        r = self.db.one("SELECT user_id, state FROM requests WHERE id=? AND ns=?", (rid, ns))
        if not r or r["user_id"] != ident.user_id:
            raise ApiError(404, "request_not_found", "запрос не найден")
        with self._active_lock:
            a = self.active.get(rid)
        if a:
            a[1].set("cancelled_by_user")
            return {"request_id": rid, "state": "cancelling"}
        return {"request_id": rid, "state": r["state"]}

    # ------------------------------------------------------------------ подтверждение обращений
    def get_proposal(self, ident, ns, pid):
        p = self.db.one("SELECT * FROM proposals WHERE id=? AND ns=? AND user_id=?", (pid, ns, ident.user_id))
        if not p:
            raise ApiError(404, "proposal_not_found", "предложение не найдено")
        return {"proposal_id": p["id"], "status": p["status"], "revision": p["revision"], "content_hash": p["content_hash"], "payload": json.loads(p["payload_json"]), "ticket_id": p["ticket_id"]}

    def confirm_proposal(self, ident, ns, pid, content_hash, idem_key):
        """Подтверждение связано с пользователем, идентификатором предложения и его содержимым (content_hash)."""
        if not isinstance(idem_key, str) or not 1 <= len(idem_key) <= 128:
            raise ApiError(422, "invalid_idempotency_key", "idempotency_key обязателен (1–128 символов)")
        p = self.db.one("SELECT * FROM proposals WHERE id=? AND ns=? AND user_id=?", (pid, ns, ident.user_id))
        if not p:
            raise ApiError(404, "proposal_not_found", "предложение не найдено")
        req_hash = sha256(f"{pid}|{content_hash}")
        root = self.tracer.root(new_id(), "confirm_proposal", proposal_id=pid, user_id=ident.user_id, ns=ns, idempotency_key=idem_key)
        try:
            prev = self.db.one("SELECT * FROM confirmations WHERE ns=? AND user_id=? AND idempotency_key=?", (ns, ident.user_id, idem_key))
            if prev:
                if prev["request_hash"] != req_hash:
                    raise ApiError(422, "idempotency_key_reuse", "ключ уже использован для другого предложения или содержимого")
                if prev["status"] == "done":
                    root.set(replay=True, ticket_id=prev["ticket_id"])
                    return {**json.loads(prev["response_json"]), "replayed": True}
            if p["status"] == "superseded":
                raise ApiError(409, "proposal_superseded", "предложение устарело: текст изменён, требуется новое подтверждение")
            if p["content_hash"] != content_hash:
                raise ApiError(409, "content_mismatch", "содержимое предложения не совпадает с подтверждаемым")
            if p["status"] == "confirmed" and not prev:
                raise ApiError(409, "already_confirmed", "по этому предложению обращение уже создано", extra={"ticket_id": p["ticket_id"]})
            if not prev:
                self.db.execute("INSERT INTO confirmations (id,ns,user_id,proposal_id,idempotency_key,request_hash,status,created_at,updated_at) VALUES (?,?,?,?,?,?,'pending',?,?) ON CONFLICT (ns,user_id,idempotency_key) DO NOTHING",
                                (new_id(), ns, ident.user_id, pid, idem_key, req_hash, now(), now()))
            payload = json.loads(p["payload_json"])
            dom = self.domain.with_ns(ns)
            with self.tracer.span(root, "tool.create_ticket.execute", payload=payload) as sp:
                try:
                    # ключ идемпотентности внешнего сервиса привязан к предложению: два разных ключа клиента не создадут два обращения
                    t, meta = dom.request("POST", "/v1/tickets", ident.token, payload, {"Idempotency-Key": f"proposal-{pid}"}, on_retry=lambda a, e: sp.set(**{f"retry_{a}": str(e)}))
                    sp.set(ticket_id=t["ticket_id"], attempts=meta["attempts"], domain_replay=meta["replay"])
                except DomainError as e:
                    sp.error(e)
                    if e.retryable:
                        raise ApiError(503, "domain_unavailable", "внешний сервис недоступен; повторите подтверждение с тем же idempotency_key", headers={"Retry-After": "2"})
                    self.db.execute("UPDATE confirmations SET status='failed', updated_at=? WHERE ns=? AND user_id=? AND idempotency_key=?", (now(), ns, ident.user_id, idem_key))
                    raise ApiError(422 if e.status in (400, 422) else 403 if e.status == 403 else 502, "ticket_rejected", e.message or e.code)
            result = {"ticket_id": t["ticket_id"], "status": t["status"], "proposal_id": pid, "replayed": False, "domain_attempts": meta["attempts"]}
            with self.db.tx() as tx:
                tx.execute("UPDATE proposals SET status='confirmed', ticket_id=?, updated_at=? WHERE id=?", (t["ticket_id"], now(), pid))
                tx.execute("UPDATE confirmations SET status='done', ticket_id=?, response_json=?, updated_at=? WHERE ns=? AND user_id=? AND idempotency_key=?",
                           (t["ticket_id"], json.dumps(result), now(), ns, ident.user_id, idem_key))
            return result
        except ApiError as e:
            root.error(e.code)
            raise
        finally:
            root.end()

    # ------------------------------------------------------------------ память
    def memory_op(self, ident, ns, op, key=None, value=None):
        try:
            if op == "create":
                return self.memory.create(ns, ident.user_id, key, value)
            if op == "update":
                return self.memory.update(ns, ident.user_id, key, value)
            if op == "delete":
                return self.memory.delete(ns, ident.user_id, key)
            if op == "list":
                return {"items": self.memory.list(ns, ident.user_id)}
        except MemoryError_ as e:
            raise ApiError({"exists": 409, "not_found": 404}.get(e.code, 422), f"memory_{e.code}", e.message)

    # ------------------------------------------------------------------ здоровье
    def health(self):
        deps = {}

        def chk(name, fn):
            t = time.perf_counter()
            try:
                fn()
                deps[name] = {"status": "ok", "ms": round((time.perf_counter() - t) * 1000, 1)}
            except Exception as e:
                deps[name] = {"status": "down", "error": f"{type(e).__name__}: {e}"[:200]}

        chk("postgres", self.db.ping)
        chk("vector_store", self.vs.ping)
        chk("domain_service", self.domain.ping)

        def idx():
            row = self.db.one("SELECT COUNT(*) AS n, SUM(CASE WHEN indexed_in=? THEN 1 ELSE 0 END) AS i FROM chunks WHERE active=1", (self.index.index_name,))
            if not row["n"]:
                raise RuntimeError("база знаний пуста: выполните make seed")
            if row["i"] != row["n"]:
                raise RuntimeError(f"индекс {self.index.index_name} не соответствует корпусу ({row['i']}/{row['n']}): выполните make seed")
            in_store = self.vs.count(self.index.index_name)  # сверка с самим хранилищем, а не только с флагами в PostgreSQL
            if in_store < row["n"]:
                raise RuntimeError(f"в векторном хранилище {in_store} точек из {row['n']} фрагментов: выполните make seed (индекс будет восстановлен)")
        chk("knowledge_index", idx)
        status = "ok" if all(d["status"] == "ok" for d in deps.values()) else "degraded"
        ex = self.tracer.exporter
        trace_export = {"enabled": bool(ex), **({"sent": ex.sent, "failed": ex.failed, "dropped": ex.dropped} if ex else {})}
        return {"status": status, "dependencies": deps, "llm": self.llm_health(), "trace_export": trace_export, "active_config": self.active_name,
                "config_versions": self.versions, "embedder": self.emb.id, "index": self.index.index_version}

    def llm_health(self):
        ts, cached = self._llm_health
        if cached and time.time() - ts < 30:
            return cached
        if not getattr(self.llm, "configured", False):
            out = {"status": "not_configured", "backend": self.llm.name, "detail": "GIGACHAT_CREDENTIALS не задан"}
        else:
            try:
                self.llm.models(timeout=6)
                out = {"status": "ok", "backend": self.llm.name}
            except LLMError as e:
                out = {"status": "unavailable", "backend": self.llm.name, "detail": f"{e.kind}: {e.message}"[:200]}
            except Exception as e:
                out = {"status": "unavailable", "backend": self.llm.name, "detail": str(e)[:200]}
        self._llm_health = (time.time(), out)
        return out

    # ------------------------------------------------------------------ тестовые детали (только ALLOW_TEST_OVERRIDES=1)
    def test_request_detail(self, ns, rid):
        r = self.db.one("SELECT * FROM requests WHERE id=? AND ns=?", (rid, ns))
        if not r:
            raise ApiError(404, "request_not_found")
        spans = self.db.query("SELECT span_id,parent_id,name,start_ts,end_ts,status,attributes_json FROM spans WHERE trace_id=? ORDER BY start_ts", (rid,))
        for s in spans:
            s["attributes"] = json.loads(s.pop("attributes_json"))
        return {"request": r, "llm_calls": self.db.query("SELECT * FROM llm_calls WHERE request_id=? ORDER BY step, attempt", (rid,)),
                "tool_calls": self.db.query("SELECT * FROM tool_calls WHERE request_id=? ORDER BY started_at", (rid,)), "spans": spans}

    def test_state(self, ns):
        return {"proposals": self.db.query("SELECT id,user_id,status,revision,content_hash,ticket_id,payload_json FROM proposals WHERE ns=? ORDER BY created_at", (ns,)),
                "memories": self.db.query("SELECT id,user_id,key,value,version,deleted FROM memories WHERE ns=?", (ns,)),
                "confirmations": self.db.query("SELECT user_id,proposal_id,idempotency_key,status,ticket_id FROM confirmations WHERE ns=?", (ns,))}
