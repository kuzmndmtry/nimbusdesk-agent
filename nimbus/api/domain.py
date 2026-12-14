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