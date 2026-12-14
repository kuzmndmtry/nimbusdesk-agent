CREATE TABLE IF NOT EXISTS agent.support_tickets (
    id BIGSERIAL PRIMARY KEY,
    ticket_id TEXT UNIQUE,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, idempotency_key)
);

CREATE INDEX IF NOT EXISTS support_tickets_owner_idx
    ON agent.support_tickets (user_id, tenant_id);
