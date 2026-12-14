CREATE TABLE IF NOT EXISTS agent.user_memory (
    id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    memory_key TEXT NOT NULL,
    memory_value TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, memory_key)
);

CREATE INDEX IF NOT EXISTS user_memory_owner_idx
    ON agent.user_memory (user_id, tenant_id);
