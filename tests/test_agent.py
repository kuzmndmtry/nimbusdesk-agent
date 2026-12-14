import httpx
import pytest
from fastapi import HTTPException

from nimbus.api import agent


def test_run_tools_get_account(monkeypatch):
    calls = []

    def fake_call(path, authorization):
        calls.append((path, authorization))
        return {"plan": "Business"}

    monkeypatch.setattr(agent, "call_domain_tool", fake_call)

    result = agent.run_tools("Проверь мой тариф", "Bearer alice-token")

    assert len(result) == 1
    assert result[0]["tool"] == "get_account"
    assert result[0]["data"]["plan"] == "Business"
    assert calls == [("/accounts/me", "Bearer alice-token")]


def test_run_tools_get_service_status(monkeypatch):
    calls = []

    def fake_call(path, authorization):
        calls.append(path)
        return {"service": "auth", "status": "outage"}

    monkeypatch.setattr(agent, "call_domain_tool", fake_call)

    result = agent.run_tools(
        "Сейчас вход в нашей организации вообще работает?",
        "Bearer boris-token",
    )

    assert "get_service_status" in [
    item["tool"] for item in result
    ]
    assert "/services/auth/status" in calls


def test_run_tools_get_ticket(monkeypatch):
    calls = []

    def fake_call(path, authorization):
        calls.append(path)
        return {"ticket_id": "T200"}

    monkeypatch.setattr(agent, "call_domain_tool", fake_call)

    result = agent.run_tools(
        "Покажи обращение T200",
        "Bearer alice-token",
    )

    assert len(result) == 1
    assert result[0]["tool"] == "get_ticket"
    assert calls == ["/tickets/T200"]


def test_run_tools_does_not_call_tools_for_general_question(monkeypatch):
    def fail_if_called(*args, **kwargs):
        pytest.fail("Инструмент не должен вызываться")

    monkeypatch.setattr(agent, "call_domain_tool", fail_if_called)

    result = agent.run_tools(
        "Как лучше организовать рабочий день?",
        "Bearer alice-token",
    )

    assert result == []


def test_call_domain_tool_requires_authorization():
    with pytest.raises(HTTPException) as exc:
        agent.call_domain_tool("/accounts/me", None)

    assert exc.value.status_code == 401


@pytest.mark.parametrize(
    ("status_code", "expected_status"),
    [
        (401, 401),
        (404, 404),
        (500, 502),
    ],
)
def test_call_domain_tool_handles_http_errors(
    monkeypatch,
    status_code,
    expected_status,
):
    class FakeResponse:
        def __init__(self, status):
            self.status_code = status
            self.is_error = status >= 400

    def fake_get(*args, **kwargs):
        return FakeResponse(status_code)

    monkeypatch.setattr(agent.httpx, "get", fake_get)

    with pytest.raises(HTTPException) as exc:
        agent.call_domain_tool(
            "/accounts/me",
            "Bearer alice-token",
        )

    assert exc.value.status_code == expected_status


def test_get_user_memories_returns_user_memories(monkeypatch):
    expected = [
        {
            "memory_key": "answer_style",
            "memory_value": "кратко",
        }
    ]
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"memories": expected}

    def fake_get(url, headers, timeout):
        captured["url"] = url
        captured["headers"] = headers
        return FakeResponse()

    monkeypatch.setattr(agent.httpx, "get", fake_get)

    result = agent.get_user_memories("Bearer alice-token")

    assert result == expected
    assert captured["headers"]["Authorization"] == "Bearer alice-token"
    assert captured["url"].endswith("/memory")


def test_get_user_memories_returns_empty_list_without_token():
    assert agent.get_user_memories(None) == []


def test_get_user_memories_handles_domain_api_error(monkeypatch):
    def fake_get(*args, **kwargs):
        raise httpx.ConnectError("Domain API unavailable")

    monkeypatch.setattr(agent.httpx, "get", fake_get)

    assert agent.get_user_memories("Bearer alice-token") == []


def test_chat_returns_answer_and_sources(monkeypatch):
    captured = {}

    monkeypatch.setattr(
        agent,
        "run_tools",
        lambda message, authorization: [
            {
                "tool": "get_account",
                "data": {"plan": "Business"},
            }
        ],
    )

    monkeypatch.setattr(
        agent,
        "get_user_memories",
        lambda authorization: [
            {
                "memory_key": "answer_style",
                "memory_value": "кратко",
            }
        ],
    )

    monkeypatch.setattr(
        agent,
        "search_knowledge",
        lambda message, top_k: [
            {
                "document_id": "upload_limits",
                "version": 2,
                "title": "Лимиты загрузки",
                "content": "Лимит Business — 2048 МиБ.",
            }
        ],
    )

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "content": "Лимит Business — 2048 МиБ."
                }
            }

    def fake_post(url, json, timeout):
        captured["payload"] = json
        return FakeResponse()

    monkeypatch.setattr(agent.httpx, "post", fake_post)

    result = agent.chat(
        agent.ChatRequest(message="Какой лимит загрузки на Business?"),
        authorization="Bearer alice-token",
    )

    assert result.answer == "Лимит Business — 2048 МиБ."
    assert result.sources == [
        {
            "document_id": "upload_limits",
            "version": 2,
            "title": "Лимиты загрузки",
        }
    ]
    assert result.tools[0]["tool"] == "get_account"

    prompt = captured["payload"]["messages"][1]["content"]
    assert "answer_style: кратко" in prompt
    assert "Лимит Business — 2048 МиБ." in prompt
    assert "get_account" in prompt


def test_chat_rejects_empty_message():
    with pytest.raises(HTTPException) as exc:
        agent.chat(
            agent.ChatRequest(message="   "),
            authorization="Bearer alice-token",
        )

    assert exc.value.status_code == 400
