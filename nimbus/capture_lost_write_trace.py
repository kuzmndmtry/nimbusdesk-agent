import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "reports" / "traces"


def main():
    token = os.getenv("NIMBUS_TOKEN_ALICE")
    if not token:
        raise RuntimeError("Не задана переменная NIMBUS_TOKEN_ALICE")

    base_url = os.getenv("DOMAIN_API_URL", "http://localhost:8001").rstrip("/")
    headers = {"Authorization": f"Bearer {token}"}

    trace = {
        "trace_type": "lost_write_retry",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "user": "alice",
        "steps": [],
    }

    with httpx.Client(timeout=30.0) as client:
        # 1. Создаём предложение.
        proposal_response = client.post(
            f"{base_url}/ticket-proposals",
            headers=headers,
            json={
                "subject": "Проверка повторного подтверждения",
                "description": "Тест идемпотентности после потери ответа.",
            },
        )
        proposal_response.raise_for_status()
        proposal = proposal_response.json()
        proposal_id = proposal["proposal_id"]

        trace["steps"].append({
            "step": "create_proposal",
            "http_status": proposal_response.status_code,
            "proposal_id": proposal_id,
            "confirmation_required": proposal.get("confirmation_required"),
        })

        # 2. Первое подтверждение: сервер создаёт заявку,
        # но тестовый клиент намеренно отбрасывает тело ответа.
        first = client.post(
            f"{base_url}/ticket-proposals/{proposal_id}/confirm",
            headers=headers,
        )
        first.raise_for_status()
        first_status = first.status_code
        first.close()

        trace["steps"].append({
            "step": "first_confirmation",
            "http_status": first_status,
            "response_discarded_by_test": True,
        })

        # 3. Повторяем тот же запрос.
        started = time.perf_counter()
        retry = client.post(
            f"{base_url}/ticket-proposals/{proposal_id}/confirm",
            headers=headers,
        )
        retry.raise_for_status()
        retry_data = retry.json()
        retry_duration = time.perf_counter() - started

        trace["steps"].append({
            "step": "retry_confirmation",
            "http_status": retry.status_code,
            "status": retry_data.get("status"),
            "ticket_id": retry_data.get("ticket_id"),
            "duration_seconds": round(retry_duration, 4),
        })

        trace["proposal_id"] = proposal_id
        trace["ticket_id"] = retry_data.get("ticket_id")
        trace["result"] = (
            "success"
            if retry_data.get("status") == "confirmed"
            and retry_data.get("ticket_id")
            else "failed"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "lost-write-retry.json"
    output.write_text(
        json.dumps(trace, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Proposal ID:", trace["proposal_id"])
    print("Ticket ID:", trace["ticket_id"])
    print("Result:", trace["result"])
    print("Trace:", output)


if __name__ == "__main__":
    main()
