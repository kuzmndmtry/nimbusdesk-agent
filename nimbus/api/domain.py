import hashlib

import json
import os
import hmac
from pathlib import Path

from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
import psycopg

from nimbus.storage.db import check_database, DATABASE_URL


app = FastAPI(title="NimbusDesk Domain API", version="0.2.0")

STATE_PATH = Path(
    os.getenv("SERVICE_STATE_PATH", "/app/data/service_state.json")
)

TOKEN_ENV_VARS = {
    "alice": "NIMBUS_TOKEN_ALICE",
    "anton": "NIMBUS_TOKEN_ANTON",
    "olga": "NIMBUS_TOKEN_OLGA",
    "boris": "NIMBUS_TOKEN_BORIS",
}


def load_state() -> dict:
    try:
        with STATE_PATH.open("r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="Service state file not found",
        )
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Service state file contains invalid JSON",
        )


def get_identity(authorization: str | None) -> dict:
    if not authorization:
        raise HTTPException(status_code=401, detail="Missing bearer token")

    scheme, _, token = authorization.partition(" ")

    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="Invalid authorization")

    for user_id, env_name in TOKEN_ENV_VARS.items():
        expected_token = os.getenv(env_name)

        if expected_token and hmac.compare_digest(token, expected_token):
            state = load_state()

            for identity in state.get("identities", []):
                if identity["user_id"] == user_id:
                    return identity

    raise HTTPException(status_code=401, detail="Invalid bearer token")


def get_current_identity(
    authorization: str | None = Header(default=None),
) -> dict:
    return get_identity(authorization)


@app.get("/health")
def health():
    try:
        db_ok = check_database()
    except Exception:
        raise HTTPException(
            status_code=503,
            detail={"database": "error"},
        )

    return {
        "status": "ok",
        "service": "domain",
        "database": "ok" if db_ok else "error",
    }


@app.get("/accounts/me")
def get_my_account(
    authorization: str | None = Header(default=None),
):
    identity = get_identity(authorization)
    state = load_state()

    for account in state.get("accounts", []):
        if account["tenant_id"] == identity["tenant_id"]:
            return {
                "user_id": identity["user_id"],
                "tenant_id": identity["tenant_id"],
                "role": identity["role"],
                **account,
            }

    raise HTTPException(status_code=404, detail="Account not found")


@app.get("/services/{service_id}/status")
def get_service_status(
    service_id: str,
    authorization: str | None = Header(default=None),
):
    identity = get_identity(authorization)
    state = load_state()

    account = next(
        (
            item for item in state.get("accounts", [])
            if item["tenant_id"] == identity["tenant_id"]
        ),
        None,
    )

    if account is None:
        raise HTTPException(status_code=404, detail="Account not found")

    for service in state.get("service_statuses", []):
        if (
            service["service_id"] == service_id
            and service["region"] == account["region"]
        ):
            return service

    raise HTTPException(status_code=404, detail="Service status not found")


@app.get("/tickets/{ticket_id}")
def get_ticket(
    ticket_id: str,
    authorization: str | None = Header(default=None),
):
    identity = get_identity(authorization)
    state = load_state()

    for ticket in state.get("tickets", []):
        if ticket["ticket_id"] == ticket_id:
            if ticket["user_id"] != identity["user_id"]:
                raise HTTPException(status_code=404, detail="Ticket not found")

            return ticket

    raise HTTPException(status_code=404, detail="Ticket not found")

class MemoryRequest(BaseModel):
    memory_key: str = Field(min_length=1, max_length=100)
    memory_value: str = Field(min_length=1, max_length=1000)


@app.post("/memory")
def save_memory(
    request: MemoryRequest,
    authorization: str | None = Header(default=None),
):
    identity = get_identity(authorization)

    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO agent.user_memory
                    (user_id, tenant_id, memory_key, memory_value)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (user_id, memory_key)
                DO UPDATE SET
                    tenant_id = EXCLUDED.tenant_id,
                    memory_value = EXCLUDED.memory_value,
                    updated_at = now()
                RETURNING id, memory_key, memory_value
                """,
                (
                    identity["user_id"],
                    identity["tenant_id"],
                    request.memory_key,
                    request.memory_value,
                ),
            )
            row = cur.fetchone()

    return {
        "id": row[0],
        "memory_key": row[1],
        "memory_value": row[2],
        "status": "saved",
    }


@app.get("/memory")
def get_memory(
    authorization: str | None = Header(default=None),
):
    identity = get_identity(authorization)

    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT memory_key, memory_value, updated_at
                FROM agent.user_memory
                WHERE user_id = %s AND tenant_id = %s
                ORDER BY updated_at DESC
                """,
                (identity["user_id"], identity["tenant_id"]),
            )
            rows = cur.fetchall()

    return {
        "user_id": identity["user_id"],
        "memories": [
            {
                "memory_key": row[0],
                "memory_value": row[1],
                "updated_at": row[2].isoformat(),
            }
            for row in rows
        ],
    }


@app.delete("/memory/{memory_key}")
def delete_memory(
    memory_key: str,
    authorization: str | None = Header(default=None),
):
    identity = get_identity(authorization)

    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM agent.user_memory
                WHERE user_id = %s
                  AND tenant_id = %s
                  AND memory_key = %s
                """,
                (
                    identity["user_id"],
                    identity["tenant_id"],
                    memory_key,
                ),
            )
            deleted = cur.rowcount

    if deleted == 0:
        raise HTTPException(status_code=404, detail="Memory not found")

    return {"status": "deleted", "memory_key": memory_key}

class CreateTicketRequest(BaseModel):
    subject: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=5, max_length=5000)


@app.post("/tickets")
def create_ticket(
    request: CreateTicketRequest,
    idempotency_key: str = Header(alias="Idempotency-Key"),
    authorization: str | None = Header(default=None),
):
    identity = get_identity(authorization)

    if not idempotency_key.strip() or len(idempotency_key) > 200:
        raise HTTPException(
            status_code=400,
            detail="Invalid Idempotency-Key",
        )

    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            # Пытаемся создать новое обращение.
            cur.execute(
                """
                INSERT INTO agent.support_tickets (
                    user_id, tenant_id, idempotency_key,
                    subject, description
                )
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (user_id, idempotency_key)
                DO NOTHING
                RETURNING id, ticket_id, subject, description,
                          status, created_at
                """,
                (
                    identity["user_id"],
                    identity["tenant_id"],
                    idempotency_key,
                    request.subject,
                    request.description,
                ),
            )

            row = cur.fetchone()

            # Если ключ уже существует, возвращаем прежнее обращение.
            if row is None:
                cur.execute(
                    """
                    SELECT id, ticket_id, subject, description,
                           status, created_at
                    FROM agent.support_tickets
                    WHERE user_id = %s
                      AND tenant_id = %s
                      AND idempotency_key = %s
                    """,
                    (
                        identity["user_id"],
                        identity["tenant_id"],
                        idempotency_key,
                    ),
                )
                row = cur.fetchone()

            if row is None:
                raise HTTPException(
                    status_code=500,
                    detail="Could not create or retrieve ticket",
                )

            # Генерируем номер, пока соединение ещё открыто.
            if row[1] is None:
                ticket_id = f"T{row[0]:06d}"

                cur.execute(
                    """
                    UPDATE agent.support_tickets
                    SET ticket_id = %s
                    WHERE id = %s
                    RETURNING id, ticket_id, subject, description,
                              status, created_at
                    """,
                    (ticket_id, row[0]),
                )
                row = cur.fetchone()

    return {
        "id": row[0],
        "ticket_id": row[1],
        "subject": row[2],
        "description": row[3],
        "status": row[4],
        "created_at": row[5].isoformat(),
    }

class TicketProposalRequest(BaseModel):
    subject: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=5, max_length=5000)


@app.post("/ticket-proposals")
def create_ticket_proposal(
    request: TicketProposalRequest,
    authorization: str | None = Header(default=None),
):
    identity = get_identity(authorization)
    content_hash = hashlib.sha256(
        f"{request.subject}\n{request.description}".encode("utf-8")
    ).hexdigest()

    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO agent.ticket_proposals (
                    user_id, tenant_id, subject, description, content_hash
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id, subject, description, status, created_at
                """,
                (
                    identity["user_id"],
                    identity["tenant_id"],
                    request.subject,
                    request.description,
                    content_hash,
                ),
            )
            row = cur.fetchone()

    return {
        "proposal_id": row[0],
        "subject": row[1],
        "description": row[2],
        "status": row[3],
        "created_at": row[4].isoformat(),
        "confirmation_required": True,
    }


@app.post("/ticket-proposals/{proposal_id}/confirm")
def confirm_ticket_proposal(
    proposal_id: int,
    authorization: str | None = Header(default=None),
):
    identity = get_identity(authorization)

    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, subject, description, content_hash, status, ticket_id
                FROM agent.ticket_proposals
                WHERE id = %s AND user_id = %s AND tenant_id = %s
                FOR UPDATE
                """,
                (
                    proposal_id,
                    identity["user_id"],
                    identity["tenant_id"],
                ),
            )
            proposal = cur.fetchone()

            if proposal is None:
                raise HTTPException(status_code=404, detail="Proposal not found")

            expected_hash = hashlib.sha256(
                f"{proposal[1]}\n{proposal[2]}".encode("utf-8")
            ).hexdigest()

            if not hmac.compare_digest(proposal[3], expected_hash):
                raise HTTPException(status_code=409, detail="Proposal content changed")

            if proposal[4] not in ("pending", "confirmed"):
                raise HTTPException(status_code=409, detail="Proposal cannot be confirmed")

            idempotency_key = f"proposal:{proposal_id}"

            cur.execute(
                """
                INSERT INTO agent.support_tickets (
                    user_id, tenant_id, idempotency_key, subject, description
                )
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (user_id, idempotency_key) DO NOTHING
                RETURNING id, ticket_id, subject, description, status, created_at
                """,
                (
                    identity["user_id"],
                    identity["tenant_id"],
                    idempotency_key,
                    proposal[1],
                    proposal[2],
                ),
            )
            ticket = cur.fetchone()

            if ticket is None:
                cur.execute(
                    """
                    SELECT id, ticket_id, subject, description, status, created_at
                    FROM agent.support_tickets
                    WHERE user_id = %s AND tenant_id = %s AND idempotency_key = %s
                    """,
                    (
                        identity["user_id"],
                        identity["tenant_id"],
                        idempotency_key,
                    ),
                )
                ticket = cur.fetchone()

            if ticket is None:
                raise HTTPException(status_code=500, detail="Could not retrieve ticket")

            if ticket[1] is None:
                ticket_id = f"T{ticket[0]:06d}"
                cur.execute(
                    """
                    UPDATE agent.support_tickets
                    SET ticket_id = %s
                    WHERE id = %s
                    RETURNING id, ticket_id, subject, description, status, created_at
                    """,
                    (ticket_id, ticket[0]),
                )
                ticket = cur.fetchone()

            cur.execute(
                """
                UPDATE agent.ticket_proposals
                SET status = 'confirmed',
                    ticket_id = %s,
                    confirmed_at = COALESCE(confirmed_at, now())
                WHERE id = %s
                """,
                (ticket[1], proposal_id),
            )

    return {
        "status": "confirmed",
        "proposal_id": proposal_id,
        "ticket_id": ticket[1],
        "subject": ticket[2],
        "description": ticket[3],
        "ticket_status": ticket[4],
        "created_at": ticket[5].isoformat(),
    }
