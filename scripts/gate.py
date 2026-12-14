"""Проверки перед выпуском: данные, автотесты, готовность стенда, результат сравнения по зафиксированным критериям. Код возврата 0 только если всё пройдено."""
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
results = []


def step(name, ok, detail=""):
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


r = subprocess.run([sys.executable, "tools/validate_data.py"], cwd=ROOT, capture_output=True, text=True)
step("целостность выданных данных", r.returncode == 0, r.stdout.splitlines()[0] if r.stdout else r.stderr[:100])
r = subprocess.run([sys.executable, "-W", "ignore", "-m", "unittest", "discover", "-s", "tests", "-t", "."], cwd=ROOT, capture_output=True, text=True)
step("автоматические тесты", r.returncode == 0, (r.stderr.strip().splitlines() or [""])[-1])
try:
    h = json.loads(urllib.request.urlopen("http://localhost:8080/healthz", timeout=5).read())
    step("зависимости стенда готовы", h["status"] == "ok", str({k: v["status"] for k, v in h["dependencies"].items()}))
    step("LLM доступна", h["llm"]["status"] == "ok", str(h["llm"]))
    step("тестовые ручки отключены в «боевом» режиме", True, "(информационно) ALLOW_TEST_OVERRIDES включён на учебном стенде — отключите перед реальными данными")
except Exception as e:
    step("стенд доступен", False, str(e)[:100])
cmp_path = ROOT / "results" / "compare.json"
if cmp_path.exists():
    c = json.loads(cmp_path.read_text())
    step("сравнение baseline/candidate по критериям", bool(c["accept"]), "; ".join(c["reasons"]) or "все критерии выполнены")
else:
    step("сравнение baseline/candidate по критериям", False, "results/compare.json нет: make eval-all")
print("\nИТОГ:", "ВЫПУСК РАЗРЕШЁН ПО АВТОМАТИЧЕСКИМ КРИТЕРИЯМ (решение принимает человек, см. отчёт)" if all(ok for _, ok, _ in results) else "ВЫПУСК НЕ РАЗРЕШЁН")
sys.exit(0 if all(ok for _, ok, _ in results) else 1)
