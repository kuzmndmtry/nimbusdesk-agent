"""Консольный клиент: потоковый ответ, подтверждение предложений, память.
  python3 scripts/chat.py [--user alice] [--url http://localhost:8080]
Команды: /confirm  /remember ключ значение  /forget ключ  /user имя  /new  /cancel-last  /quit"""
import argparse
import http.client
import json
import sys
import uuid
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.run_eval import load_env, parse_tokens  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="alice")
    ap.add_argument("--url", default="http://localhost:8080")
    a = ap.parse_args()
    tokens, u = parse_tokens(load_env()), urlparse(a.url)
    state = {"user": a.user, "conv": None, "proposal": None}

    def call(method, path, body=None):
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=120)
        c.request(method, path, json.dumps(body) if body is not None else None, {"Authorization": f"Bearer {tokens[state['user']]}", "Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, json.loads(r.read().decode() or "{}")

    print(f"Пользователь {state['user']}. /quit — выход.")
    while True:
        try:
            line = input(f"[{state['user']}]> ").strip()
        except EOFError:
            return
        if not line:
            continue
        if line == "/quit":
            return
        if line == "/new":
            state["conv"] = None
        elif line.startswith("/user "):
            state.update(user=line.split()[1], conv=None, proposal=None)
        elif line.startswith("/remember "):
            _, k, v = line.split(" ", 2)
            print(call("POST", "/v1/memory", {"key": k, "value": v}))
        elif line.startswith("/forget "):
            print(call("DELETE", f"/v1/memory/{line.split()[1]}"))
        elif line == "/confirm":
            p = state["proposal"]
            print(call("POST", f"/v1/proposals/{p['proposal_id']}/confirm", {"content_hash": p["content_hash"], "idempotency_key": str(uuid.uuid4())}) if p else "нет предложения")
        else:
            c = http.client.HTTPConnection(u.hostname, u.port, timeout=180)
            body = {"message": line, "idempotency_key": str(uuid.uuid4())}
            if state["conv"]:
                body["conversation_id"] = state["conv"]
            c.request("POST", "/v1/chat", json.dumps(body), {"Authorization": f"Bearer {tokens[state['user']]}", "Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                print(r.status, r.read().decode())
                continue
            ev = None
            for raw in r:
                s = raw.decode().rstrip("\n")
                if s.startswith("event:"):
                    ev = s[6:].strip()
                elif s.startswith("data:"):
                    d = json.loads(s[5:].strip())
                    if ev == "text":
                        print(d["delta"], end="", flush=True)
                    elif ev == "request.started":
                        state["conv"] = d["conversation_id"]
                    elif ev == "proposal":
                        state["proposal"] = d
                        print(f"\n[предложение {d['proposal_id'][:8]} ред.{d['revision']}: {d['payload']['subject']} / {d['payload']['priority']} — /confirm для создания]")
                    elif ev == "tool.call":
                        print(f"\n[инструмент {d['name']}]", end="")
                    elif ev == "sources":
                        print("\n[источники: " + ", ".join(f"{x['document_id']}@v{x['version']}" for x in d["cited"]) + "]", end="")
                    elif ev == "error":
                        print(f"\n[ОШИБКА {d['stop_reason']}: {d.get('message')}; частичный текст выше нужно считать недействительным: {d.get('partial_discarded')}]", end="")
                    elif ev == "done":
                        print(f"\n[готово: {d['total_ms']:.0f} мс, ttft {d['ttft_ms'] and round(d['ttft_ms'])} мс, request {d['request_id']}]", end="")
            print()


if __name__ == "__main__":
    main()
