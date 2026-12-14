CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS agent.knowledge_chunks (
    id BIGSERIAL PRIMARY KEY,
    document_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    chunk_id TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    scope TEXT NOT NULL,
    tenant_id TEXT,
    status TEXT NOT NULL,
    source_kind TEXT,
    is_active BOOLEAN NOT NULL DEFAULT FALSE,
    embedding vector(768) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, version, chunk_id)
);

CREATE INDEX IF NOT EXISTS knowledge_chunks_active_idx
    ON agent.knowledge_chunks (is_active, scope, document_id);

CREATE INDEX IF NOT EXISTS knowledge_chunks_embedding_idx
    ON agent.knowledge_chunks
    USING hnsw (embedding vector_cosine_ops);
