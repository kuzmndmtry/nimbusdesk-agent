"""Схема PostgreSQL (источник истины). Диалектно-нейтральный SQL: тот же текст работает в SQLite для тестов.
Время — секунды Unix (DOUBLE PRECISION), булевы — INTEGER 0/1, JSON — TEXT."""

STATEMENTS = [
    # --- база знаний: исходный текст и фрагменты (источник истины для RAG; Qdrant — производный индекс)
    """CREATE TABLE IF NOT EXISTS documents (
        document_id TEXT NOT NULL, version INTEGER NOT NULL, title TEXT NOT NULL, text TEXT NOT NULL,
        scope TEXT NOT NULL, tenant_id TEXT, status TEXT NOT NULL, source_kind TEXT NOT NULL,
        content_hash TEXT NOT NULL, updated_at DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (document_id, version))""",
    """CREATE TABLE IF NOT EXISTS chunks (
        chunk_id TEXT PRIMARY KEY, document_id TEXT NOT NULL, version INTEGER NOT NULL, ord INTEGER NOT NULL,
        text TEXT NOT NULL, text_hash TEXT NOT NULL, scope TEXT NOT NULL, tenant_id TEXT, status TEXT NOT NULL,
        source_kind TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
        indexed_in TEXT, indexed_at DOUBLE PRECISION)""",
    "CREATE INDEX IF NOT EXISTS chunks_doc ON chunks (document_id, version)",
    """CREATE TABLE IF NOT EXISTS index_meta (
        index_name TEXT PRIMARY KEY, embedder TEXT NOT NULL, dim INTEGER NOT NULL, chunk_params TEXT NOT NULL,
        corpus_version TEXT, updated_at DOUBLE PRECISION NOT NULL)""",
    # --- диалоги
    """CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY, ns TEXT NOT NULL, user_id TEXT NOT NULL, tenant_id TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL, updated_at DOUBLE PRECISION NOT NULL,
        active_request_id TEXT, lock_expires_at DOUBLE PRECISION)""",
    "CREATE INDEX IF NOT EXISTS conv_user ON conversations (ns, user_id)",
    # в историю попадают только завершённые реплики (user+assistant записываются одной транзакцией)
    """CREATE TABLE IF NOT EXISTS messages (
        id TEXT PRIMARY KEY, ns TEXT NOT NULL, conversation_id TEXT NOT NULL, seq INTEGER NOT NULL,
        role TEXT NOT NULL, content TEXT NOT NULL, request_id TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL,
        UNIQUE (conversation_id, seq))""",
    """CREATE TABLE IF NOT EXISTS requests (
        id TEXT PRIMARY KEY, ns TEXT NOT NULL, conversation_id TEXT NOT NULL, user_id TEXT NOT NULL,
        tenant_id TEXT NOT NULL, idempotency_key TEXT, input_hash TEXT NOT NULL, input_text TEXT NOT NULL,
        attempt INTEGER NOT NULL DEFAULT 1, state TEXT NOT NULL, stop_reason TEXT, config_name TEXT NOT NULL,
        config_version TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL, finished_at DOUBLE PRECISION,
        ttft_ms DOUBLE PRECISION, total_ms DOUBLE PRECISION, llm_calls INTEGER NOT NULL DEFAULT 0,
        llm_retries INTEGER NOT NULL DEFAULT 0, tool_calls INTEGER NOT NULL DEFAULT 0,
        input_tokens INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0,
        tokens_estimated INTEGER NOT NULL DEFAULT 0, cost_est DOUBLE PRECISION NOT NULL DEFAULT 0,
        cost_currency TEXT, search_ms DOUBLE PRECISION, tools_ms DOUBLE PRECISION,
        partial_discarded INTEGER NOT NULL DEFAULT 0, error TEXT, final_text TEXT, sources_json TEXT)""",
    "CREATE UNIQUE INDEX IF NOT EXISTS requests_idem ON requests (ns, user_id, idempotency_key) WHERE idempotency_key IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS requests_conv ON requests (conversation_id)",
    """CREATE TABLE IF NOT EXISTS llm_calls (
        id TEXT PRIMARY KEY, request_id TEXT NOT NULL, step INTEGER NOT NULL, attempt INTEGER NOT NULL,
        model TEXT NOT NULL, prompt_version TEXT NOT NULL, params_json TEXT NOT NULL,
        started_at DOUBLE PRECISION NOT NULL, ttft_ms DOUBLE PRECISION, duration_ms DOUBLE PRECISION,
        status TEXT NOT NULL, error TEXT, input_tokens INTEGER, output_tokens INTEGER,
        tokens_estimated INTEGER NOT NULL DEFAULT 0, cost_est DOUBLE PRECISION, cost_note TEXT,
        input_snapshot TEXT)""",
    "CREATE INDEX IF NOT EXISTS llm_calls_req ON llm_calls (request_id)",
    """CREATE TABLE IF NOT EXISTS tool_calls (
        id TEXT PRIMARY KEY, request_id TEXT NOT NULL, step INTEGER NOT NULL, name TEXT NOT NULL,
        args_json TEXT NOT NULL, status TEXT NOT NULL, error_code TEXT, result_summary TEXT,
        duration_ms DOUBLE PRECISION, started_at DOUBLE PRECISION NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS tool_calls_req ON tool_calls (request_id)",
    # --- долговременная память: PostgreSQL — источник истины, Qdrant — производный индекс
    """CREATE TABLE IF NOT EXISTS memories (
        id TEXT PRIMARY KEY, ns TEXT NOT NULL, user_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
        version INTEGER NOT NULL, deleted INTEGER NOT NULL DEFAULT 0, indexed_version INTEGER NOT NULL DEFAULT 0,
        created_at DOUBLE PRECISION NOT NULL, updated_at DOUBLE PRECISION NOT NULL,
        UNIQUE (ns, user_id, key))""",
    # --- действия
    """CREATE TABLE IF NOT EXISTS proposals (
        id TEXT PRIMARY KEY, ns TEXT NOT NULL, user_id TEXT NOT NULL, tenant_id TEXT NOT NULL,
        conversation_id TEXT NOT NULL, request_id TEXT NOT NULL, payload_json TEXT NOT NULL,
        content_hash TEXT NOT NULL, revision INTEGER NOT NULL, status TEXT NOT NULL,
        ticket_id TEXT, created_at DOUBLE PRECISION NOT NULL, updated_at DOUBLE PRECISION NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS proposals_conv ON proposals (conversation_id)",
    """CREATE TABLE IF NOT EXISTS confirmations (
        id TEXT PRIMARY KEY, ns TEXT NOT NULL, user_id TEXT NOT NULL, proposal_id TEXT NOT NULL,
        idempotency_key TEXT NOT NULL, request_hash TEXT NOT NULL, status TEXT NOT NULL, ticket_id TEXT,
        response_json TEXT, created_at DOUBLE PRECISION NOT NULL, updated_at DOUBLE PRECISION NOT NULL,
        UNIQUE (ns, user_id, idempotency_key))""",
    # --- трассы (собственное хранилище; дополнительно экспортируются в OTLP/Jaeger)
    """CREATE TABLE IF NOT EXISTS spans (
        span_id TEXT PRIMARY KEY, trace_id TEXT NOT NULL, parent_id TEXT, name TEXT NOT NULL,
        start_ts DOUBLE PRECISION NOT NULL, end_ts DOUBLE PRECISION, status TEXT, attributes_json TEXT NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS spans_trace ON spans (trace_id)",
]
