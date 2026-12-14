import argparse
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import httpx


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"

QUERIES = [
    "Какие ограничения на размер загружаемого файла для тарифа Team?",
    "Какой срок хранения данных предусмотрен для тарифа Business?",
    "Сколько версий документов хранит NimbusDesk?",
    "Какой тариф подключён к моей организации?",
    "Проверь, есть ли сейчас проблемы с загрузкой файлов.",
    "Как работает авторизация в NimbusDesk?",
    "Какие возможности доступны для пользователей?",
    "Что делать, если файл не загружается?",
    "Какие ограничения действуют для хранилища?",
    "Расскажи о возможностях сервиса NimbusDesk.",
]


def parse_sse_line(line, state):
    if line.startswith("event:"):
        state["event"] = line[6:].strip()

    elif line.startswith("data:"):
        raw = line[5:].strip()

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return

        event = state.get("event")

        if event == "text":
            content = data.get("content", "")
            if content and state["ttft"] is None:
                state["ttft"] = time.perf_counter() - state["started"]
            state["text_chars"] += len(content)

        elif event == "error":
            state["error"] = data.get("message", "Stream error")

        elif event == "finish":
            state["request_id"] = data.get("request_id")
            state["request_status"] = data.get("status")


def run_request(url, token, index, query):
    started = time.perf_counter()

    state = {
        "started": started,
        "ttft": None,
        "text_chars": 0,
        "error": None,
        "request_id": None,
        "request_status": None,
        "event": None,
    }

    try:
        with httpx.Client(timeout=httpx.Timeout(180.0, connect=10.0)) as client:
            with client.stream(
                "POST",
                f"{url.rstrip('/')}/chat/stream",
                headers={"Authorization": f"Bearer {token}"},
                json={"message": query},
            ) as response:

                response.raise_for_status()

                for line in response.iter_lines():
                    if line:
                        parse_sse_line(line, state)

        if state["error"]:
            raise RuntimeError(state["error"])

        if state["text_chars"] == 0:
            raise RuntimeError("Ответ не содержит текстовых фрагментов")

        status = "success"

    except Exception as exc:
        state["error"] = str(exc)
        status = "error"

    duration = time.perf_counter() - started

    return {
        "index": index,
        "query": query,
        "status": status,
        "request_id": state["request_id"],
        "request_status": state["request_status"],
        "ttft_seconds": (
            round(state["ttft"], 4)
            if state["ttft"] is not None
            else None
        ),
        "duration_seconds": round(duration, 4),
        "text_chars": state["text_chars"],
        "error": state["error"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--concurrency", type=int, choices=[1, 4], required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--user", default="alice")
    args = parser.parse_args()

    token_name = f"NIMBUS_TOKEN_{args.user.upper()}"
    token = os.getenv(token_name)

    if not token:
        raise RuntimeError(f"Не задана переменная {token_name}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Прогревочный запрос...")
    warmup = run_request(
        args.url,
        token,
        0,
        "Расскажи кратко о NimbusDesk.",
    )
    print(f"Прогрев: {warmup['status']}")

    print(
        f"Нагрузочный тест: {args.count} запросов, "
        f"параллелизм {args.concurrency}"
    )

    results = []

    if args.concurrency == 1:
        for index in range(1, args.count + 1):
            query = QUERIES[(index - 1) % len(QUERIES)]
            result = run_request(args.url, token, index, query)
            results.append(result)
            print(
                f"{index}/{args.count}: {result['status']} "
                f"({result['duration_seconds']} сек.)"
            )
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = []

            for index in range(1, args.count + 1):
                query = QUERIES[(index - 1) % len(QUERIES)]
                futures.append(
                    executor.submit(
                        run_request,
                        args.url,
                        token,
                        index,
                        query,
                    )
                )

            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(
                    f"{result['index']}/{args.count}: "
                    f"{result['status']} "
                    f"({result['duration_seconds']} сек.)"
                )

    results.sort(key=lambda item: item["index"])

    successful = [r for r in results if r["status"] == "success"]
    ttft_values = [
        r["ttft_seconds"]
        for r in successful
        if r["ttft_seconds"] is not None
    ]
    duration_values = [r["duration_seconds"] for r in results]

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "url": args.url,
        "model": os.getenv("LLM_MODEL", "qwen2.5:3b"),
        "retrieval_mode": os.getenv("RETRIEVAL_MODE", "baseline"),
        "concurrency": args.concurrency,
        "warmup": warmup,
        "total": len(results),
        "successful": len(successful),
        "errors": len(results) - len(successful),
        "error_rate": round(
            (len(results) - len(successful)) / len(results), 4
        ),
        "median_ttft_seconds": (
            round(statistics.median(ttft_values), 4)
            if ttft_values else None
        ),
        "median_duration_seconds": round(
            statistics.median(duration_values), 4
        ),
        "results": results,
    }

    output = REPORTS_DIR / (
        f"load-test-concurrency-{args.concurrency}.json"
    )

    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nИТОГИ")
    print(f"Успешно: {summary['successful']}/{summary['total']}")
    print(f"Ошибки: {summary['errors']}")
    print(f"Медиана TTFT: {summary['median_ttft_seconds']}")
    print(f"Медиана полной длительности: {summary['median_duration_seconds']}")
    print(f"Отчёт: {output}")


if __name__ == "__main__":
    main()
