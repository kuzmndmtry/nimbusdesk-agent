import uuid
import psycopg
import os

import pytest
from fastapi.testclient import TestClient

from nimbus.api import domain


@pytest.fixture
def client():
    domain.STATE_PATH = domain.Path(__file__).resolve().parents[1] / "data" / "service_state.json"
    return TestClient(domain.app)


@pytest.fixture
def tokens():
    alice = os.getenv("NIMBUS_TOKEN_ALICE")
    anton = os.getenv("NIMBUS_TOKEN_ANTON")

    if not alice or not anton:
        pytest.skip("Не заданы NIMBUS_TOKEN_ALICE и NIMBUS_TOKEN_ANTON")

    return {
        "alice": {"Authorization": f"Bearer {alice}"},
        "anton": {"Authorization": f"Bearer {anton}"},
    }


def test_ticket_is_not_accessible_to_another_user(client, tokens):
    # Alice создаёт обращение.
    created = client.post(
        "/tickets",
        headers={
            **tokens["alice"],
            "Idempotency-Key": "test-access-001",
        },
        json={
            "subject": "Test access control",
            "description": "Checking that another user cannot read this ticket.",
        },
    )
    print("DOMAIN ERROR:", created.text)
    assert created.status_code == 200
    ticket_id = created.json()["ticket_id"]

    # Anton не должен получить обращение Alice.
    response = client.get(
        f"/tickets/{ticket_id}",
        headers=tokens["anton"],
    )

    assert response.status_code == 404


def test_memory_is_isolated_between_users(client, tokens):
    memory_key = "test_private_memory"

    # Alice сохраняет личную память.
    saved = client.post(
        "/memory",
        headers=tokens["alice"],
        json={
            "memory_key": memory_key,
            "memory_value": "PRIVATE-ALICE-TEST",
        },
    )
    assert saved.status_code == 200

    # Alice видит свою память.
    alice_memory = client.get(
        "/memory",
        headers=tokens["alice"],
    )
    assert alice_memory.status_code == 200
    assert any(
        item["memory_key"] == memory_key
        and item["memory_value"] == "PRIVATE-ALICE-TEST"
        for item in alice_memory.json()["memories"]
    )

    # Anton не видит память Alice.
    anton_memory = client.get(
        "/memory",
        headers=tokens["anton"],
    )
    assert anton_memory.status_code == 200
    assert all(
        item["memory_key"] != memory_key
        for item in anton_memory.json()["memories"]
    )

    # Удаляем тестовую запись.
    deleted = client.delete(
        f"/memory/{memory_key}",
        headers=tokens["alice"],
    )
    assert deleted.status_code == 200


def test_ticket_proposal_requires_confirmation(client, tokens):
    # Создаём предложение.
    proposal = client.post(
        "/ticket-proposals",
        headers=tokens["alice"],
        json={
            "subject": "Test confirmation",
            "description": "This ticket must be created only after confirmation.",
        },
    )

    assert proposal.status_code == 200
    data = proposal.json()

    assert data["confirmation_required"] is True
    assert data["status"] == "pending"

    proposal_id = data["proposal_id"]

    # До подтверждения обращение не должно существовать.
    assert "ticket_id" not in data

    # Подтверждаем предложение.
    confirmed = client.post(
        f"/ticket-proposals/{proposal_id}/confirm",
        headers=tokens["alice"],
    )

    assert confirmed.status_code == 200
    assert confirmed.json()["status"] == "confirmed"
    assert confirmed.json()["ticket_id"].startswith("T")


def test_repeated_confirmation_creates_only_one_ticket(client, tokens):
    proposal = client.post(
        "/ticket-proposals",
        headers=tokens["alice"],
        json={
            "subject": "Test idempotency",
            "description": "Repeated confirmation must return the same ticket.",
        },
    )

    assert proposal.status_code == 200
    proposal_id = proposal.json()["proposal_id"]

    # Первое подтверждение.
    first = client.post(
        f"/ticket-proposals/{proposal_id}/confirm",
        headers=tokens["alice"],
    )
    assert first.status_code == 200

    # Повторное подтверждение.
    second = client.post(
        f"/ticket-proposals/{proposal_id}/confirm",
        headers=tokens["alice"],
    )
    assert second.status_code == 200

    # Должен вернуться тот же ticket_id.
    assert first.json()["ticket_id"] == second.json()["ticket_id"]

    # Идентификатор обращения должен быть реальным.
    assert first.json()["ticket_id"].startswith("T")


def test_another_user_cannot_confirm_proposal(client, tokens):
    proposal = client.post(
        "/ticket-proposals",
        headers=tokens["alice"],
        json={
            "subject": "Private proposal",
            "description": "Only Alice can confirm this proposal.",
        },
    )

    assert proposal.status_code == 200
    proposal_id = proposal.json()["proposal_id"]

    # Anton не может подтвердить предложение Alice.
    response = client.post(
        f"/ticket-proposals/{proposal_id}/confirm",
        headers=tokens["anton"],
    )

    assert response.status_code == 404



def test_ticket_retry_after_lost_response_returns_same_ticket(client, tokens):
    idempotency_key = f"test-lost-response-{uuid.uuid4().hex}"

    payload = {
        "subject": "Test lost response",
        "description": "Retry must not create a duplicate ticket.",
    }

    # Первый запрос создаёт обращение.
    first = client.post(
        "/tickets",
        headers={
            **tokens["alice"],
            "Idempotency-Key": idempotency_key,
        },
        json=payload,
    )
    assert first.status_code == 200

    # Считаем, что ответ первого запроса потерялся.
    # Клиент повторяет запрос с тем же ключом.
    second = client.post(
        "/tickets",
        headers={
            **tokens["alice"],
            "Idempotency-Key": idempotency_key,
        },
        json=payload,
    )
    assert second.status_code == 200

    # Повтор должен вернуть прежний ticket_id.
    ticket_id = first.json()["ticket_id"]
    assert second.json()["ticket_id"] == ticket_id

    # В PostgreSQL должна быть ровно одна запись.
    with psycopg.connect(domain.DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*)
                FROM agent.support_tickets
                WHERE user_id = %s AND idempotency_key = %s
                """,
                ("alice", idempotency_key),
            )
            count = cur.fetchone()[0]

    assert count == 1
