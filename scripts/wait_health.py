"""Ждёт готовности стенда и записывает время запуска (results/startup.json). Код 0 — обязательные зависимости готовы (LLM показывается отдельно)."""
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
url = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080") + "/healthz"
limit = float(sys.argv[2]) if len(sys.argv) > 2 else 120
t0, last = time.time(), None
while time.time() - t0 < limit:
    try:
        r = urllib.request.urlopen(url, timeout=5)
        last = json.loads(r.read())
    except urllib.error.HTTPError as e:
        last = json.loads(e.read() or b"{}")
    except Exception as e:
        last = {"status": "unreachable", "error": str(e)}
    if last.get("status") == "ok" or (last.get("dependencies") and last["dependencies"].get("knowledge_index", {}).get("status") == "down"
                                      and all(d["status"] == "ok" for k, d in last["dependencies"].items() if k != "knowledge_index")):
        break
    time.sleep(1)
secs = round(time.time() - t0, 1)
print(json.dumps({"seconds_to_ready": secs, **last}, ensure_ascii=False, indent=2))
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "startup.json").write_text(json.dumps({"seconds_to_ready": secs, "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "health": last}, ensure_ascii=False, indent=2))
if last.get("status") == "ok":
    sys.exit(0)
if last.get("dependencies", {}).get("knowledge_index", {}).get("status") == "down":
    print("\nСтенд поднят, но база знаний не загружена: выполните make seed", file=sys.stderr)
    sys.exit(0)
sys.exit(1)
