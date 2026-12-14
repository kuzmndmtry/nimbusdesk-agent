"""Векторные хранилища: Qdrant (REST, постоянное) и in-memory (тесты). Фильтры — в формате Qdrant."""
import json
import math
import socket
import threading
import urllib.error
import urllib.request
import uuid

NS_UUID = uuid.UUID("6f1c2b52-5b6a-4a0f-9c55-2a3f8f8e9d10")


def point_id(key: str) -> str:
    """Детерминированный UUID из стабильного ключа: повторный upsert не создаёт дубликат."""
    return str(uuid.uuid5(NS_UUID, key))


class VectorUnavailable(Exception):
    pass


def match_filter(payload: dict, flt: dict) -> bool:
    """Мини-интерпретатор фильтра Qdrant (must / should / must_not, match.value, вложенные фильтры)."""
    if not flt:
        return True

    def cond(c):
        if "key" in c:
            return payload.get(c["key"]) == c["match"]["value"]
        return match_filter(payload, c)

    if any(not cond(c) for c in flt.get("must", [])):
        return False
    if any(cond(c) for c in flt.get("must_not", [])):
        return False
    should = flt.get("should", [])
    return not should or any(cond(c) for c in should)


class MemoryVectorStore:
    def __init__(self):
        self.cols, self.dims, self.available, self._lock = {}, {}, True, threading.RLock()

    def _chk(self):
        if not self.available:
            raise VectorUnavailable("vector store unavailable (simulated)")

    def ping(self):
        self._chk()
        return True

    def ensure_collection(self, name, dim):
        self._chk()
        with self._lock:
            self.cols.setdefault(name, {})
            self.dims[name] = dim

    def drop_collection(self, name):
        self._chk()
        with self._lock:
            self.cols.pop(name, None)

    def upsert(self, name, points):
        self._chk()
        with self._lock:
            for p in points:
                self.cols[name][p["id"]] = {"vector": p["vector"], "payload": dict(p["payload"])}

    def search(self, name, vector, limit, flt=None):
        self._chk()
        with self._lock:
            rows = []
            for pid, rec in self.cols.get(name, {}).items():
                if match_filter(rec["payload"], flt or {}):
                    score = sum(a * b for a, b in zip(vector, rec["vector"]))
                    rows.append({"id": pid, "score": score, "payload": dict(rec["payload"])})
        rows.sort(key=lambda r: -r["score"])
        return rows[:limit]

    def delete(self, name, ids):
        self._chk()
        with self._lock:
            for i in ids:
                self.cols.get(name, {}).pop(i, None)

    def set_payload(self, name, ids, payload):
        self._chk()
        with self._lock:
            for i in ids:
                if i in self.cols.get(name, {}):
                    self.cols[name][i]["payload"].update(payload)

    def count(self, name):
        self._chk()
        return len(self.cols.get(name, {}))


class QdrantStore:
    """Минимальный REST-клиент Qdrant без сторонних зависимостей."""

    def __init__(self, url, timeout=5.0):
        self.url, self.timeout = url.rstrip("/"), timeout

    def _req(self, method, path, body=None, ok=(200,)):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode() or "{}")
        except urllib.error.HTTPError as e:
            if e.code in ok:
                return {}
            if e.code == 404:
                return None
            raise VectorUnavailable(f"qdrant HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}")
        except (urllib.error.URLError, socket.timeout, OSError) as e:
            raise VectorUnavailable(f"qdrant: {e}")

    def ping(self):
        self._req("GET", "/collections")
        return True

    def ensure_collection(self, name, dim):
        if self._req("GET", f"/collections/{name}") is None:
            self._req("PUT", f"/collections/{name}", {"vectors": {"size": dim, "distance": "Cosine"}}, ok=(200, 409))
        for field in ("status", "scope", "tenant_id", "ns", "user_id"):
            self._req("PUT", f"/collections/{name}/index", {"field_name": field, "field_schema": "keyword"}, ok=(200, 409))

    def drop_collection(self, name):
        self._req("DELETE", f"/collections/{name}")

    def upsert(self, name, points):
        for i in range(0, len(points), 64):
            self._req("PUT", f"/collections/{name}/points?wait=true", {"points": points[i:i + 64]})

    def search(self, name, vector, limit, flt=None):
        body = {"vector": vector, "limit": limit, "with_payload": True}
        if flt:
            body["filter"] = flt
        res = self._req("POST", f"/collections/{name}/points/search", body)
        if res is None:
            raise VectorUnavailable(f"collection {name} not found")
        return [{"id": r["id"], "score": r["score"], "payload": r.get("payload", {})} for r in res.get("result", [])]

    def delete(self, name, ids):
        if ids:
            self._req("POST", f"/collections/{name}/points/delete?wait=true", {"points": ids})

    def set_payload(self, name, ids, payload):
        if ids:
            self._req("POST", f"/collections/{name}/points/payload?wait=true", {"payload": payload, "points": ids})

    def count(self, name):
        res = self._req("POST", f"/collections/{name}/points/count", {"exact": True})
        return (res or {}).get("result", {}).get("count", 0)


def make_vectorstore(settings):
    return QdrantStore(settings.qdrant_url) if settings.qdrant_url else MemoryVectorStore()
