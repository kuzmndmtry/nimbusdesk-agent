"""Создаёт .env с СЛУЧАЙНЫМИ токенами тестовых идентичностей (начальных паролей/ключей в данных нет). Существующий .env не перезаписывается."""
import json
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
env = ROOT / ".env"
if env.exists():
    print(".env уже существует — оставляю без изменений")
    sys.exit(0)
ids = [i["user_id"] for i in json.loads((ROOT / "data/service_state.json").read_text(encoding="utf-8"))["identities"]]
tokens = ",".join(f"{u}={secrets.token_urlsafe(24)}" for u in ids)
template = (ROOT / ".env.example").read_text(encoding="utf-8").replace("NIMBUS_TOKENS=", f"NIMBUS_TOKENS={tokens}")
env.write_text(template, encoding="utf-8")
env.chmod(0o600)
print(f".env создан ({len(ids)} токенов). Задайте GIGACHAT_CREDENTIALS в .env или в окружении.")
