import json
import os
import hmac
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException

from nimbus.storage.db import check_database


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