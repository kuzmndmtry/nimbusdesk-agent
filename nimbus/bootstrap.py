"""Сборка приложения из окружения."""
import json
import sys
from pathlib import Path

from .config import ROOT, Settings, load_config
from .db import DB
from .domain_client import DomainClient
from .embeddings import make_embedder
from .gigachat import GigaChatAuth, GigaChatLLM
from .rag import KnowledgeIndex
from .service import App
from .simulator import RuleBasedLLM
from .tracing import OtlpExporter
from .util import Redactor
from .vectorstore import make_vectorstore


def load_all_configs(root=ROOT):
    return {p.stem: load_config(p.stem, root) for p in sorted((root / "configs").glob("*.toml")) if p.stem not in ("prices", "release_criteria")}


def build(settings=None, db=None, vstore=None, llm=None, embedder=None, domain=None, configs=None):
    s = settings or Settings()
    redactor = Redactor.from_env()
    configs = configs or load_all_configs()
    db = db or DB(s.database_url)
    db.init_schema()
    base = configs[s.active_config]
    auth = GigaChatAuth(s, redactor)
    embedder = embedder or make_embedder(s, base, redactor, auth)
    vstore = vstore or make_vectorstore(s)
    index = KnowledgeIndex(db, vstore, embedder)
    index.refresh_corpus_version()
    from .vectorstore import MemoryVectorStore
    if isinstance(vstore, MemoryVectorStore) and not s.qdrant_url:
        docs = db.query("SELECT * FROM documents")
        if docs:  # режим без Qdrant: векторы живут в памяти процесса и теряются при перезапуске — перестраиваем из PostgreSQL
            index.ingest(docs)
            log(f"QDRANT_URL не задан: индекс перестроен в памяти процесса из PostgreSQL ({len(docs)} версий документов). Для постоянного индекса используйте Qdrant.")
    if llm is None:
        llm = RuleBasedLLM() if s.llm_backend == "simulator" else GigaChatLLM(s, auth)
    domain = domain or DomainClient(s.domain_url)
    exporter = OtlpExporter(s.otlp_url) if s.otlp_url else None
    return App(s, db, vstore, embedder, index, llm, configs, domain, redactor, exporter)


def load_documents(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def log(msg):
    print(msg, file=sys.stderr, flush=True)
