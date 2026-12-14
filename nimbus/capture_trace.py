import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "reports" / "traces"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument(
        "--message",
        default="Какой максимальный размер загружаемого файла на тарифе Team?",
    )
    parser.add_argument("--user", default="alice")
    args = parser.parse_args()

    token_name = f"NIMBUS_TOKEN_{args.user.upper()}"
    token = os.getenv(token_name)

    if not token:
        raise RuntimeError(f"Не задана переменная {token_name}")

    events = []
    text_parts = []
    ttft = None
    request_id = None
    final_status = None
    current_event = None

    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()

    with httpx.Client(timeout=httpx.Timeout(180.0, connect=10.0)) as client:
        with client.stream(
            "POST",
            f"{args.url.rstrip('/')}/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={"message": args.message},
        ) as response:
            response.raise_for_status()
            http_status = response.status_code

            for line in response.iter_lines():
                if line.startswith("event:"):
                    current_event = line[6:].strip()

                elif line.startswith("data:"):
                    raw = line[5:].strip()
                    try:
                        data = json.loads(raw)
                    except json.JSONDecodeError:
                        continue

                    events.append({
                        "event": current_event,
                        "data": data,
                    })

                    if current_event == "text":
                        content = data.get("content", "")
                        if content:
                            if ttft is None:
                                ttft = time.perf_counter() - started
                            text_parts.append(content)

                    elif current_event == "sources":
                        sources = data.get("items", [])

                    elif current_event == "tools":
                        tools = data.get("items", [])

                    elif current_event == "finish":
                        request_id = data.get("request_id", request_id)
                        final_status = data.get("status", final_status)

                    elif current_event == "error":
                        final_status = "failed"

    duration = time.perf_counter() - started

    trace = {
        "trace_type": "normal_request",
        "started_at": started_at,
        "request_id": request_id,
        "user": args.user,
        "message": args.message,
        "http_status": http_status,
        "status": final_status or "unknown",
        "model": os.getenv("LLM_MODEL", "qwen2.5:3b"),
        "retrieval_mode": os.getenv("RETRIEVAL_MODE", "baseline"),
        "config_version": os.getenv("CONFIG_VERSION", "not-set"),
        "ttft_seconds": round(ttft, 4) if ttft is not None else None,
        "duration_seconds": round(duration, 4),
        "answer": "".join(text_parts),
        "sources": locals().get("sources", []),
        "tools": locals().get("tools", []),
        "events": events,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "normal-request.json"
    output.write_text(
        json.dumps(trace, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Request ID: {request_id}")
    print(f"Status: {final_status}")
    print(f"Sources: {len(trace['sources'])}")
    print(f"TTFT: {trace['ttft_seconds']}")
    print(f"Duration: {trace['duration_seconds']}")
    print(f"Trace: {output}")


if __name__ == "__main__":
    main()
