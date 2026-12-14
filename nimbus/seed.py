"""make seed: загрузка выданных данных. Идемпотентно: повторный запуск не создаёт дубликатов и не уничтожает новые обращения/диалоги/память.
  python -m nimbus.seed                       загрузить data/knowledge.jsonl, инициализировать схему, засеять сервис предметной области
  python -m nimbus.seed --docs path.jsonl     загрузить другой набор (например, копию с изменённым документом)
  python -m nimbus.seed --reindex             перестроить индекс базы знаний из PostgreSQL
  python -m nimbus.seed --rebuild-memory-index  восстановить индекс памяти из PostgreSQL (удалённые факты не восстанавливаются)"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

from .bootstrap import build, load_documents, log
from .config import Settings


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs")
    ap.add_argument("--reindex", action="store_true")
    ap.add_argument("--rebuild-memory-index", action="store_true")
    a = ap.parse_args(argv)
    s = Settings()
    if s.llm_backend != "simulator" and not s.gigachat_credentials and s.embeddings_provider in ("", "auto", "gigachat"):
        if s.embeddings_provider == "gigachat":
            log("ОШИБКА: EMBEDDINGS_PROVIDER=gigachat, но GIGACHAT_CREDENTIALS не задан")
            return 2
        log("ВНИМАНИЕ: GIGACHAT_CREDENTIALS не задан -> офлайн-эмбеддер hash (не семантический). Для рабочего режима задайте ключ и повторите make seed.")
    app = build(s)
    out = {"embedder": app.emb.id, "index": app.index.index_name}
    if a.rebuild_memory_index:
        out["memory"] = app.memory.rebuild_index()
    else:
        docs = load_documents(Path(a.docs) if a.docs else s.data_dir / "knowledge.jsonl")
        out["knowledge"] = app.index.reindex_all() if a.reindex else app.index.ingest(docs)
        app.index.refresh_corpus_version()
        out["corpus_version"] = app.index.corpus_version
        try:
            req = urllib.request.Request(s.domain_url.rstrip("/") + "/_admin/seed", method="POST", data=b"{}")
            urllib.request.urlopen(req, timeout=5).read()
            out["domain_service"] = "seeded (idempotent)"
        except Exception as e:
            out["domain_service"] = f"недоступен: {e}"
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
