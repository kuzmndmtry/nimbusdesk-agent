"""Долговременная память пользователя.

Источник истины — PostgreSQL (таблица memories: владелец, стабильный id, версия, признак удаления).
Qdrant хранит ТОЛЬКО вектор и идентификаторы (ns, user_id, memory_id, version); значение факта всегда читается из PostgreSQL.
Проверка актуальности найденной записи: запись существует, не удалена, принадлежит тому же (ns, user_id).
Версия в индексе устарела -> используем текущее значение из PostgreSQL (и чиним индекс).
Удалённая запись, оставшаяся в векторном индексе (отставание), в контекст не попадает."""
from .util import new_id, now
from .vectorstore import VectorUnavailable, point_id


class MemoryError_(Exception):
    def __init__(self, code, message=""):
        super().__init__(message or code)
        self.code, self.message = code, message or code


class MemoryService:
    def __init__(self, db, vstore, embedder, fault_check=lambda ns, name: False):
        self.db, self.vs, self.emb, self.fault = db, vstore, embedder, fault_check
        self.collection = f"memories__{embedder.id}"
        self._ready = False

    def _ensure(self):
        if not self._ready:
            self.vs.ensure_collection(self.collection, self.emb.dim)
            self._ready = True

    # ---------------------------------------------------------------- CRUD
    def create(self, ns, user_id, key, value):
        key, value = self._valid(key, value)
        row = self.db.one("SELECT * FROM memories WHERE ns=? AND user_id=? AND key=?", (ns, user_id, key))
        if row and not row["deleted"]:
            raise MemoryError_("exists", f"факт «{key}» уже существует; используйте обновление")
        if row:  # повторное создание после удаления: тот же стабильный id, версия растёт
            self.db.execute("UPDATE memories SET value=?, version=version+1, deleted=0, updated_at=? WHERE id=?", (value, now(), row["id"]))
            mid = row["id"]
        else:
            mid = new_id()
            self.db.execute("INSERT INTO memories (id,ns,user_id,key,value,version,deleted,indexed_version,created_at,updated_at) VALUES (?,?,?,?,?,1,0,0,?,?)",
                            (mid, ns, user_id, key, value, now(), now()))
        self._index(mid)
        return self.get(ns, user_id, key)

    def update(self, ns, user_id, key, value):
        key, value = self._valid(key, value)
        n = self.db.execute("UPDATE memories SET value=?, version=version+1, updated_at=? WHERE ns=? AND user_id=? AND key=? AND deleted=0", (value, now(), ns, user_id, key))
        if not n:
            raise MemoryError_("not_found", f"факт «{key}» не найден")
        mid = self.db.one("SELECT id FROM memories WHERE ns=? AND user_id=? AND key=?", (ns, user_id, key))["id"]
        self._index(mid)
        return self.get(ns, user_id, key)

    def delete(self, ns, user_id, key):
        row = self.db.one("SELECT id FROM memories WHERE ns=? AND user_id=? AND key=? AND deleted=0", (ns, user_id, key))
        if not row:
            raise MemoryError_("not_found", f"факт «{key}» не найден")
        # значение стирается (tombstone без содержимого); версия растёт
        self.db.execute("UPDATE memories SET deleted=1, value='', version=version+1, updated_at=? WHERE id=?", (now(), row["id"]))
        try:
            if self.fault(ns, "stale_vector_memory"):
                raise VectorUnavailable("simulated index lag: delete not applied")
            self._ensure()
            self.vs.delete(self.collection, [point_id(row["id"])])
        except VectorUnavailable:
            pass  # источник истины уже обновлён; запись в индексе устареет и будет отсечена проверкой
        return {"key": key, "deleted": True}

    def get(self, ns, user_id, key):
        r = self.db.one("SELECT id,key,value,version,deleted,updated_at FROM memories WHERE ns=? AND user_id=? AND key=?", (ns, user_id, key))
        return self._pub(r) if r and not r["deleted"] else None

    def list(self, ns, user_id):
        return [self._pub(r) for r in self.db.query("SELECT id,key,value,version,deleted,updated_at FROM memories WHERE ns=? AND user_id=? AND deleted=0 ORDER BY key", (ns, user_id))]

    @staticmethod
    def _pub(r):
        return {"memory_id": r["id"], "key": r["key"], "value": r["value"], "version": r["version"], "updated_at": r["updated_at"]}

    @staticmethod
    def _valid(key, value):
        if not isinstance(key, str) or not key.strip() or len(key) > 64 or not all(c.isalnum() or c in "_-." for c in key):
            raise MemoryError_("invalid_key", "ключ: 1–64 символа, буквы/цифры/_-.")
        if not isinstance(value, str) or not value.strip() or len(value) > 500:
            raise MemoryError_("invalid_value", "значение: непустая строка до 500 символов")
        return key.strip(), value.strip()

    # ---------------------------------------------------------------- индекс
    def _index(self, memory_id):
        r = self.db.one("SELECT * FROM memories WHERE id=?", (memory_id,))
        try:
            self._ensure()
            vec = self.emb.embed([f"{r['key']}: {r['value']}"])[0]
            self.vs.upsert(self.collection, [{"id": point_id(memory_id), "vector": vec, "payload": {
                "ns": r["ns"], "user_id": r["user_id"], "memory_id": memory_id, "version": r["version"]}}])
            self.db.execute("UPDATE memories SET indexed_version=? WHERE id=?", (r["version"], memory_id))
        except Exception:
            pass  # факт сохранён в PostgreSQL; indexed_version отстаёт -> попадёт в выдачу как «ожидает индексации»

    def rebuild_index(self):
        """Восстановление индекса из PostgreSQL: пересоздаём коллекцию и добавляем ТОЛЬКО неудалённые факты."""
        self.vs.drop_collection(self.collection)
        self._ready = False
        self._ensure()
        rows = self.db.query("SELECT * FROM memories WHERE deleted=0")
        if rows:
            vecs = self.emb.embed([f"{r['key']}: {r['value']}" for r in rows])
            self.vs.upsert(self.collection, [{"id": point_id(r["id"]), "vector": v, "payload": {
                "ns": r["ns"], "user_id": r["user_id"], "memory_id": r["id"], "version": r["version"]}} for r, v in zip(rows, vecs)])
            for r in rows:
                self.db.execute("UPDATE memories SET indexed_version=version WHERE id=?", (r["id"],))
        self.db.execute("UPDATE memories SET indexed_version=0 WHERE deleted=1")
        return {"indexed": len(rows)}

    # ---------------------------------------------------------------- поиск
    def retrieve(self, ns, user_id, query, top_k=5):
        """Возвращает (items, trace). Значения — только из PostgreSQL."""
        trace = {"mode": "vector", "candidates": [], "dropped": [], "stale_versions": 0, "pending_index": 0, "degraded": None}
        items, seen = [], set()
        try:
            self._ensure()
            qv = self.emb.embed([query])[0]
            res = self.vs.search(self.collection, qv, max(top_k * 3, 10), {"must": [
                {"key": "ns", "match": {"value": ns}}, {"key": "user_id", "match": {"value": user_id}}]})
            ids = [r["payload"].get("memory_id") for r in res]
            rows = {}
            if ids:
                ph = ",".join("?" * len(ids))
                rows = {r["id"]: r for r in self.db.query(f"SELECT * FROM memories WHERE id IN ({ph})", tuple(ids))}
            for r in res:
                mid = r["payload"].get("memory_id")
                row = rows.get(mid)
                trace["candidates"].append({"memory_id": mid, "score": round(r["score"], 4), "payload_version": r["payload"].get("version")})
                if row is None or row["deleted"] or row["ns"] != ns or row["user_id"] != user_id:
                    trace["dropped"].append({"memory_id": mid, "reason": "deleted_or_foreign"})
                    continue
                if row["version"] != r["payload"].get("version"):
                    trace["stale_versions"] += 1
                if mid in seen:
                    continue
                seen.add(mid)
                items.append({**self._pub(row), "score": round(r["score"], 4)})
        except VectorUnavailable as e:
            trace["mode"], trace["degraded"] = "postgres_fallback", f"vector_unavailable: {e}"
        except Exception as e:  # ошибка эмбеддингов и т.п. — деградация, а не отказ запроса
            trace["mode"], trace["degraded"] = "postgres_fallback", f"{type(e).__name__}: {e}"
        # факты, не попавшие в индекс (сбой записи в Qdrant): берём из PostgreSQL
        for row in self.db.query("SELECT * FROM memories WHERE ns=? AND user_id=? AND deleted=0 AND indexed_version<>version", (ns, user_id)):
            if row["id"] not in seen:
                seen.add(row["id"])
                trace["pending_index"] += 1
                items.append({**self._pub(row), "score": None})
        if trace["mode"] == "postgres_fallback":
            for row in self.db.query("SELECT * FROM memories WHERE ns=? AND user_id=? AND deleted=0 ORDER BY updated_at DESC", (ns, user_id)):
                if row["id"] not in seen:
                    seen.add(row["id"])
                    items.append({**self._pub(row), "score": None})
        return items[:top_k], trace
