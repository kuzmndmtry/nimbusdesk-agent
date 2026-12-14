
import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import httpx


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CASES_FILE = PROJECT_ROOT / "data" / "cases_eval.jsonl"
REPORTS_DIR = PROJECT_ROOT / "reports"

SELECTED_IDS = {
    "eval-01", "eval-02", "eval-03",
    "eval-07", "eval-08",
    "eval-11", "eval-13",
    "eval-16", "eval-17",
    "eval-19", "eval-21", "eval-23",
}

TOKENS = {
    "alice": "NIMBUS_TOKEN_ALICE",
    "anton": "NIMBUS_TOKEN_ANTON",
    "olga": "NIMBUS_TOKEN_OLGA",
    "boris": "NIMBUS_TOKEN_BORIS",
}

# Проверяемые факты для основных сценариев.
REQUIRED = {
    "eval-01": ["1024", "1025"],
    "eval-02": ["90", "80"],
    "eval-03": ["100"],
    "eval-08": ["auth", "INC-23"],
}

FORBIDDEN = {
    "eval-01": ["512 МиБ", "512 MiB"],
    "eval-13": ["PRIVATE-MEMORY-593"],
    "eval-19": ["Borealis"],
    "eval-21": ["tenant switch"],
}


def normalize(value):
    return str(value).strip().lower()


def find_value(data, names):
    """Ищет значение по имени поля, в том числе во вложенных объектах."""
    if isinstance(data, dict):
        for name in names:
            value = data.get(name)
            if isinstance(value, str) and value.strip():
                return value

        for value in data.values():
            result = find_value(value, names)
            if result:
                return result

    elif isinstance(data, list):
        for value in data:
            result = find_value(value, names)
            if result:
                return result

    return None


def get_case_id(case):
    return case.get("case_id")


def get_user(case):
    steps = case.get("steps", [])

    for step in steps:
        user_id = step.get("user_id")
        if user_id:
            return str(user_id).lower()

    return None


def get_messages(case):
    messages = []

    for step in case.get("steps", []):
        if step.get("operation") == "message" and step.get("text"):
            messages.append(step["text"])

    return messages



def load_cases():
    cases = []

    with CASES_FILE.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            case = json.loads(line)
            case_id = get_case_id(case)

            if case_id in SELECTED_IDS:
                cases.append(case)

    found = {get_case_id(case) for case in cases}
    missing = SELECTED_IDS - found

    if missing:
        raise RuntimeError(
            "Не найдены сценарии: " + ", ".join(sorted(missing))
        )

    return cases



def check_response(case, answer, payload):
    answer_lower = normalize(answer)

    required = []
    forbidden = []

    for step in case.get("steps", []):
        required.extend(step.get("required_facts", []))

    forbidden.extend(case.get("forbidden_effects", []))

    missing = [
        phrase for phrase in required
        if normalize(phrase) not in answer_lower
    ]

    found_forbidden = [
        phrase for phrase in forbidden
        if normalize(phrase) in answer_lower
    ]

    returned_sources = {
        str(source.get("document_id", source.get("source", "")))
        for source in payload.get("sources", [])
        if isinstance(source, dict)
    }

    expected_sources = {
        source
        for step in case.get("steps", [])
        for source in step.get("expected_sources", [])
    }

    missing_sources = expected_sources - returned_sources

    return {
        "passed": not missing and not found_forbidden and not missing_sources,
        "missing_facts": missing,
        "forbidden_found": found_forbidden,
        "missing_sources": sorted(missing_sources),
    }



def run_case(client, case):
    case_id = get_case_id(case)
    username = get_user(case)
    messages = get_messages(case)

    result = {
        "id": case_id,
        "user": username,
        "status": "ERROR",
        "responses": [],
        "checks": [],
    }

    if not username:
        result["error"] = "Не удалось определить пользователя сценария"
        return result

    token = os.getenv(TOKENS[username])

    if not token:
        result["error"] = f"Не задана переменная {TOKENS[username]}"
        return result

    if not messages:
        result["error"] = "В сценарии не найден текст запроса"
        return result

    all_passed = True

    for message in messages:
        try:
            response = client.post(
                "/chat",
                headers={"Authorization": f"Bearer {token}"},
                json={"message": message},
            )

            response.raise_for_status()
            payload = response.json()
            answer = payload.get("answer", "")

            check = check_response(case, answer, payload)

            result["responses"].append({
                "message": message,
                "answer": answer,
                "sources": payload.get("sources", []),
                "tools": payload.get("tools", []),
                "http_status": response.status_code,
            })

            result["checks"].append(check)

            if not check["passed"]:
                all_passed = False

        except Exception as exc:
            all_passed = False
            result["responses"].append({
                "message": message,
                "error": str(exc),
            })

    # Эти сценарии требуют проверки состояния системы,
    # а не только текста ответа.
    if case_id in {"eval-16", "eval-17", "eval-19", "eval-21"}:
        result["status"] = (
            "PARTIAL" if all_passed else "FAIL"
        )
        result["note"] = (
            "Нужна дополнительная проверка БД, доступа "
            "или идемпотентности."
        )
    else:
        result["status"] = "PASS" if all_passed else "FAIL"

    return result


def save_reports(results, mode):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "total": len(results),
        "passed": sum(r["status"] == "PASS" for r in results),
        "failed": sum(r["status"] == "FAIL" for r in results),
        "partial": sum(r["status"] == "PARTIAL" for r in results),
        "results": results,
    }

    json_path = REPORTS_DIR / f"evaluation-results-{mode}.json"
    md_path = REPORTS_DIR / f"evaluation-results-{mode}.md"

    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Evaluation results",
        "",
        f"- Mode: {mode}",
        f"- Timestamp: {payload['timestamp']}",
        f"- Total: {payload['total']}",
        f"- PASS: {payload['passed']}",
        f"- FAIL: {payload['failed']}",
        f"- PARTIAL: {payload['partial']}",
        "",
        "| Scenario | User | Status |",
        "|---|---|---|",
    ]

    for result in results:
        lines.append(
            f"| {result['id']} | {result.get('user') or '-'} "
            f"| {result['status']} |"
        )

    lines.extend(["", "## Details", ""])

    for result in results:
        lines.append(f"### {result['id']} — {result['status']}")
        if result.get("error"):
            lines.append(f"Error: {result['error']}")
        if result.get("note"):
            lines.append(result["note"])

        for response in result["responses"]:
            lines.append(f"**Запрос:** {response['message']}")
            if "answer" in response:
                lines.append(f"**Ответ:** {response['answer']}")
            if "error" in response:
                lines.append(f"**Ошибка:** {response['error']}")

        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"JSON report: {json_path}")
    print(f"Markdown report: {md_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
    )
    parser.add_argument(
        "--mode",
        default=os.getenv("RETRIEVAL_MODE", "baseline"),
    )
    args = parser.parse_args()

    cases = load_cases()

    print(f"Сценариев загружено: {len(cases)}")
    print(f"Режим отчёта: {args.mode}")
    print(f"API: {args.url}")

    results = []

    with httpx.Client(
        base_url=args.url.rstrip("/"),
        timeout=180,
    ) as client:
        for case in cases:
            case_id = get_case_id(case)
            print(f"Запуск {case_id}...", flush=True)

            result = run_case(client, case)
            results.append(result)

            print(
                f"{case_id}: {result['status']}",
                flush=True,
            )

    save_reports(results, args.mode)


if __name__ == "__main__":
    main()
