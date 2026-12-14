"""RAG: загрузка документов, фрагменты, идемпотентная индексация, поиск с фильтрами актуальности и доступа.

Источник истины — PostgreSQL (documents/chunks). Qdrant — производный индекс; найденный в нём фрагмент
ПЕРЕПРОВЕРЯЕТСЯ по PostgreSQL (актуальность и доступ) до передачи модели."""
import math
import re
import time
from collections import Counter

from .util import canonical_json, now, sha256
from .vectorstore import VectorUnavailable, point_id

CHUNK_PARAMS = {"max_chars": 600, "overlap_sentences": 1, "embed_prefix": "title"}
_SENT = re.compile(r"(?<=[.!?])\s+")
_TOKEN = re.compile(r"[\w\-]+", re.UNICODE)
_STOP = {"и", "в", "на", "не", "что", "как", "ли", "по", "для", "это", "или", "а", "у", "к", "с", "из", "до", "я", "мы", "нас", "наш", "мой", "ни", "же", "то", "ее", "её"}


def chunk_text(text: str, max_chars=600, overlap=1):
    sents = [s.strip() for s in _SENT.split(text.strip()) if s.strip()]
    chunks, cur = [], []
    for s in sents:
        if cur and sum(len(x) + 1 for x in cur) + len(s) > max_chars:
            chunks.append(" ".join(cur))
            cur = cur[-overlap:] if overlap else []
        cur.append(s)
    if cur:
        chunks.append(" ".join(cur))
    return chunks or [text.strip()]


def tokens(text: str):
    """Токены для BM25: слова, составные идентификаторы (note-731), их части и усечённые основы (грубая морфология)."""
    out = []
    for w in _TOKEN.findall(text.lower()):
        if w in _STOP:
            continue
        out.append(w)
        if "-" in w:
            out.extend(p for p in w.split("-") if p)
        if len(w) > 5 and not w.isdigit():
            out.append("~" + w[:5])
    return out


def access_ok(rec: dict, ctx) -> bool:
    """Правило доступа: public — всем; tenant — своей организации; operator — оператору своей организации."""
    if rec["scope"] == "public":
        return True
    if rec["tenant_id"] != ctx.tenant_id:
        return False
    return rec["scope"] == "tenant" or (rec["scope"] == "operator" and ctx.role == "operator")


def access_filter(ctx) -> dict:
    """Фильтр Qdrant: только действующие и доступные пользователю фрагменты."""
    clauses = [{"must": [{"key": "scope", "match": {"value": "public"}}]},
               {"must": [{"key": "scope", "match": {"value": "tenant"}}, {"key": "tenant_id", "match": {"value": ctx.tenant_id}}]}]
    if ctx.role == "operator":
        clauses.append({"must": [{"key": "scope", "match": {"value": "operator"}}, {"key": "tenant_id", "match": {"value": ctx.tenant_id}}]})
    return {"must": [{"key": "status", "match": {"value": "current"}}], "should": clauses}


class SearchResult:
    def __init__(self, hits, trace):
        self.hits, self.trace = hits, trace


class KnowledgeIndex:
    def __init__(self, db, vstore, embedder, corpus_version=None):
        self.db, self.vs, self.emb = db, vstore, embedder
        self.index_name = f"kb__{embedder.id}__{sha256(canonical_json(CHUNK_PARAMS))[:6]}"
        self.corpus_version = corpus_version

    def refresh_corpus_version(self):
        rows = self.db.query("SELECT document_id, version, content_hash, status FROM documents ORDER BY document_id, version")
        self.corpus_version = sha256(canonical_json(rows))[:10] if rows else "empty"
        return self.corpus_version

    @property
    def index_version(self):
        return f"{self.index_name}@{self.corpus_version or 'n/a'}"

    # ------------------------------------------------------------------ индексация
    def ingest(self, docs):
        """Идемпотентная загрузка. Возвращает счётчики. Повтор той же версии не создаёт дубликатов и не вызывает эмбеддинги."""
        stats = {"documents_new": 0, "documents_changed": 0, "documents_same": 0, "chunks_embedded": 0, "chunks_skipped": 0}
        self.vs.ensure_collection(self.index_name, self.emb.dim)
        # самовосстановление: флаги indexed_in в PostgreSQL не доказывают, что векторы есть в хранилище (потеря тома/перезапуск in-memory)
        active = self.db.one("SELECT COUNT(*) AS n FROM chunks WHERE indexed_in=?", (self.index_name,))["n"]
        if active and self.vs.count(self.index_name) < active:
            self.db.execute("UPDATE chunks SET indexed_in=NULL WHERE indexed_in=?", (self.index_name,))
            stats["healed_index"] = True
        for doc in docs:
            chash = sha256(canonical_json({k: doc[k] for k in ("title", "text", "scope", "tenant_id", "source_kind")}))
            row = self.db.one("SELECT content_hash, status FROM documents WHERE document_id=? AND version=?", (doc["document_id"], doc["version"]))
            if row is None:
                stats["documents_new"] += 1
            elif row["content_hash"] != chash:
                stats["documents_changed"] += 1
            else:
                stats["documents_same"] += 1
            with self.db.tx() as tx:
                if row is None:
                    tx.execute("INSERT INTO documents (document_id,version,title,text,scope,tenant_id,status,source_kind,content_hash,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                               (doc["document_id"], doc["version"], doc["title"], doc["text"], doc["scope"], doc["tenant_id"], doc["status"], doc["source_kind"], chash, now()))
                elif row["content_hash"] != chash:
                    tx.execute("UPDATE documents SET title=?,text=?,scope=?,tenant_id=?,status=?,source_kind=?,content_hash=?,updated_at=? WHERE document_id=? AND version=?",
                               (doc["title"], doc["text"], doc["scope"], doc["tenant_id"], doc["status"], doc["source_kind"], chash, now(), doc["document_id"], doc["version"]))
            self._sync_chunks(doc, stats)
        self._refresh_statuses()
        self.db.execute("""INSERT INTO index_meta (index_name, embedder, dim, chunk_params, corpus_version, updated_at) VALUES (?,?,?,?,?,?)
                           ON CONFLICT (index_name) DO UPDATE SET corpus_version=excluded.corpus_version, updated_at=excluded.updated_at""",
                        (self.index_name, self.emb.id, self.emb.dim, canonical_json(CHUNK_PARAMS), self.corpus_version, now()))
        return stats

    def _sync_chunks(self, doc, stats):
        parts = chunk_text(doc["text"], CHUNK_PARAMS["max_chars"], CHUNK_PARAMS["overlap_sentences"])
        to_embed = []
        for n, text in enumerate(parts):
            cid = f"{doc['document_id']}@v{doc['version']}#{n}"
            th = sha256(text + "|" + doc["title"] + "|" + doc["scope"] + "|" + str(doc["tenant_id"]))
            row = self.db.one("SELECT text_hash, indexed_in FROM chunks WHERE chunk_id=?", (cid,))
            if row is None:
                self.db.execute("INSERT INTO chunks (chunk_id,document_id,version,ord,text,text_hash,scope,tenant_id,status,source_kind,active) VALUES (?,?,?,?,?,?,?,?,?,?,1)",
                                (cid, doc["document_id"], doc["version"], n, text, th, doc["scope"], doc["tenant_id"], doc["status"], doc["source_kind"]))
            elif row["text_hash"] != th:
                self.db.execute("UPDATE chunks SET text=?,text_hash=?,scope=?,tenant_id=?,indexed_in=NULL WHERE chunk_id=?", (text, th, doc["scope"], doc["tenant_id"], cid))
                row = None
            if row is not None and row["indexed_in"] == self.index_name:
                stats["chunks_skipped"] += 1
                continue
            to_embed.append((cid, n, text))
        # лишние фрагменты, если документ стал короче
        self.db.execute("DELETE FROM chunks WHERE document_id=? AND version=? AND ord>=?", (doc["document_id"], doc["version"], len(parts)))
        if not to_embed:
            return
        vecs = self.emb.embed([f"{doc['title']}\n{t}" for _, _, t in to_embed])
        pts = [{"id": point_id(cid), "vector": v, "payload": {
            "chunk_id": cid, "document_id": doc["document_id"], "version": doc["version"], "scope": doc["scope"],
            "tenant_id": doc["tenant_id"], "status": doc["status"], "source_kind": doc["source_kind"]}} for (cid, _, _), v in zip(to_embed, vecs)]
        self.vs.upsert(self.index_name, pts)
        for cid, _, _ in to_embed:
            self.db.execute("UPDATE chunks SET indexed_in=?, indexed_at=? WHERE chunk_id=?", (self.index_name, now(), cid))
        stats["chunks_embedded"] += len(to_embed)

    def _refresh_statuses(self):
        """Для каждого document_id действует только максимальная версия со статусом current; остальные выводятся из обычного поиска
        (в PostgreSQL и, наилучшим образом, в Qdrant)."""
        docs = self.db.query("SELECT document_id, version, status FROM documents")
        cur_ver = {}
        for d in docs:
            if d["status"] == "current":
                cur_ver[d["document_id"]] = max(cur_ver.get(d["document_id"], 0), d["version"])
        changed = []
        for d in docs:
            want = "current" if cur_ver.get(d["document_id"]) == d["version"] else "obsolete"
            if want != d["status"]:
                self.db.execute("UPDATE documents SET status=? WHERE document_id=? AND version=?", (want, d["document_id"], d["version"]))
                changed.append((d["document_id"], d["version"], want))
        for doc_id, ver, want in changed:
            self.db.execute("UPDATE chunks SET status=?, active=? WHERE document_id=? AND version=?", (want, 1 if want == "current" else 0, doc_id, ver))
            ids = [point_id(r["chunk_id"]) for r in self.db.query("SELECT chunk_id FROM chunks WHERE document_id=? AND version=?", (doc_id, ver))]
            try:
                self.vs.set_payload(self.index_name, ids, {"status": want})
            except VectorUnavailable:
                pass  # PostgreSQL остаётся источником истины; перепроверка при поиске отсечёт устаревшее
        # синхронизация active/status для чанков (на случай расхождений)
        self.db.execute("UPDATE chunks SET status=(SELECT status FROM documents d WHERE d.document_id=chunks.document_id AND d.version=chunks.version)")
        self.db.execute("UPDATE chunks SET active=CASE WHEN status='current' THEN 1 ELSE 0 END")
        return changed

    def reindex_all(self):
        """Полная перестройка производного индекса из PostgreSQL."""
        try:
            self.vs.drop_collection(self.index_name)
        except VectorUnavailable:
            raise
        self.db.execute("UPDATE chunks SET indexed_in=NULL")
        docs = self.db.query("SELECT * FROM documents")
        return self.ingest(docs)

    # ------------------------------------------------------------------ поиск
    def _load_chunks(self, chunk_ids):
        if not chunk_ids:
            return {}
        ph = ",".join("?" * len(chunk_ids))
        rows = self.db.query(f"""SELECT c.chunk_id,c.document_id,c.version,c.text,c.scope,c.tenant_id,c.source_kind,d.title,d.status
                                 FROM chunks c JOIN documents d ON d.document_id=c.document_id AND d.version=c.version
                                 WHERE c.chunk_id IN ({ph})""", tuple(chunk_ids))
        return {r["chunk_id"]: r for r in rows}

    def _lexical(self, query, ctx, limit):
        rows = self.db.query("""SELECT c.chunk_id,c.document_id,c.version,c.text,c.scope,c.tenant_id,c.source_kind,d.title,d.status
                                FROM chunks c JOIN documents d ON d.document_id=c.document_id AND d.version=c.version
                                WHERE d.status='current' AND c.active=1""")
        rows = [r for r in rows if access_ok(r, ctx)]
        docs_tok = [tokens(r["title"] + " " + r["text"]) for r in rows]
        n = len(rows)
        if not n:
            return []
        avgdl = sum(len(t) for t in docs_tok) / n or 1.0
        df = Counter(tok for t in docs_tok for tok in set(t))
        q = tokens(query)
        scored = []
        for r, toks in zip(rows, docs_tok):
            tf, dl, s = Counter(toks), len(toks), 0.0
            for term in q:
                if term in tf:
                    idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                    s += idf * tf[term] * 2.2 / (tf[term] + 1.2 * (0.25 + 0.75 * dl / avgdl))
            if s > 0:
                scored.append((s, r))
        scored.sort(key=lambda x: -x[0])
        return [(r["chunk_id"], s, r) for s, r in scored[:limit]]

    def _dense(self, query, ctx, limit):
        qv = self.emb.embed([query])[0]
        res = self.vs.search(self.index_name, qv, limit, access_filter(ctx))
        return [(r["payload"].get("chunk_id"), r["score"]) for r in res]

    def search(self, query, ctx, mode="dense", top_k=5, pool=20, min_score=0.0, rrf_k=60, fallback_lexical=True) -> SearchResult:
        t0 = time.perf_counter()
        trace = {"query": query, "mode": mode, "top_k": top_k, "index_version": self.index_version, "min_score": min_score,
                 "filters": {"status": "current", "scope_rule": "public | tenant(own) | operator(own, role=operator)",
                             "tenant_id": ctx.tenant_id, "role": ctx.role, "qdrant_filter": access_filter(ctx)},
                 "degraded": None, "rejected_after_recheck": []}
        dense, lexical, fused = [], [], {}
        try:
            if mode in ("dense", "hybrid"):
                dense = self._dense(query, ctx, pool)
        except VectorUnavailable as e:
            trace["degraded"] = f"vector_unavailable: {e}"
            if not fallback_lexical:
                raise
        if mode == "hybrid" or (trace["degraded"] and fallback_lexical):
            lexical = self._lexical(query, ctx, pool)
            if trace["degraded"]:
                trace["degraded"] += "; fallback=lexical"
        lex_rows = {cid: row for cid, _, row in lexical}
        loaded = self._load_chunks([c for c, _ in dense])
        loaded.update(lex_rows)
        if mode == "hybrid" or (trace["degraded"] and not dense):
            for rank, (cid, s) in enumerate(dense):
                fused.setdefault(cid, {"dense": s, "lexical": None})["rrf"] = fused.get(cid, {}).get("rrf", 0) + 1.0 / (rrf_k + rank + 1)
            for rank, (cid, s, _) in enumerate(lexical):
                f = fused.setdefault(cid, {"dense": None, "lexical": None})
                f["lexical"], f["rrf"] = s, f.get("rrf", 0) + 1.0 / (rrf_k + rank + 1)
            ranked = sorted(fused.items(), key=lambda kv: -kv[1]["rrf"])
            scored = [(cid, v["rrf"], v) for cid, v in ranked]
        else:
            scored = [(cid, s, {"dense": s, "lexical": None}) for cid, s in dense]
        hits = []
        for cid, score, comp in scored:
            rec = loaded.get(cid)
            # перепроверка по источнику истины (PostgreSQL): актуальность и доступ
            if rec is None or rec["status"] != "current" or not access_ok(rec, ctx):
                trace["rejected_after_recheck"].append(cid)
                continue
            if mode == "dense" and score < min_score:
                continue
            hits.append({"chunk_id": cid, "document_id": rec["document_id"], "version": rec["version"], "title": rec["title"],
                         "text": rec["text"], "scope": rec["scope"], "source_kind": rec["source_kind"], "score": round(score, 5),
                         "dense_score": None if comp.get("dense") is None else round(comp["dense"], 5),
                         "lexical_score": None if comp.get("lexical") is None else round(comp["lexical"], 5)})
            if len(hits) >= top_k:
                break
        trace["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        trace["hits"] = [{k: h[k] for k in ("chunk_id", "document_id", "version", "score", "dense_score", "lexical_score")} for h in hits]
        return SearchResult(hits, trace)
