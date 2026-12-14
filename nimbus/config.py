"""Версионируемая конфигурация (TOML) + настройки окружения. Секреты — только из окружения."""
import json
import os
import tomllib
from pathlib import Path

from .util import canonical_json, sha256

ROOT = Path(__file__).resolve().parents[1]


class Config:
    """Конфигурация агента (baseline/candidate). Неизменяема после загрузки."""

    def __init__(self, raw: dict, prompt_text: str, prices: dict):
        self.raw = raw
        self.name = raw["meta"]["name"]
        self.prompt_text = prompt_text
        self.prompt_version = raw["prompt"]["version"]
        self.prices = prices

    def __getitem__(self, k):
        return self.raw[k]

    def section(self, name):
        return self.raw.get(name, {})

    def fingerprint(self, extra: dict) -> str:
        """Короткий идентификатор набора версий: конфигурация + текст подсказки + схемы инструментов + индекс."""
        payload = {"config": self.raw, "prompt_sha": sha256(self.prompt_text), **extra}
        return f"{self.name}@{sha256(canonical_json(payload))[:12]}"


def load_prices(path=None) -> dict:
    path = Path(path or ROOT / "configs" / "prices.toml")
    return tomllib.loads(path.read_text(encoding="utf-8"))


def load_config(name_or_path: str, root: Path = ROOT) -> Config:
    p = Path(name_or_path)
    if not p.suffix:
        p = root / "configs" / f"{name_or_path}.toml"
    raw = tomllib.loads(p.read_text(encoding="utf-8"))
    prompt_path = root / raw["prompt"]["file"]
    return Config(raw, prompt_path.read_text(encoding="utf-8"), load_prices(root / "configs" / "prices.toml"))


class Settings:
    """Параметры окружения (подключения, секреты, флаги стенда)."""

    def __init__(self, env=None):
        e = env if env is not None else os.environ
        g = e.get
        self.database_url = g("DATABASE_URL", "sqlite:///:memory:")
        self.qdrant_url = g("QDRANT_URL", "")
        self.domain_url = g("DOMAIN_URL", "http://127.0.0.1:8081")
        self.data_dir = Path(g("DATA_DIR", str(ROOT / "data")))
        self.active_config = g("ACTIVE_CONFIG", "baseline")
        self.llm_backend = g("LLM_BACKEND", "gigachat")  # gigachat | simulator
        self.embeddings_provider = g("EMBEDDINGS_PROVIDER", "")  # '' -> из конфигурации; auto|gigachat|hash
        self.gigachat_credentials = g("GIGACHAT_CREDENTIALS", "")
        self.gigachat_scope = g("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
        self.gigachat_base_url = g("GIGACHAT_BASE_URL", "https://gigachat.devices.sberbank.ru/api/v1")
        self.gigachat_oauth_url = g("GIGACHAT_OAUTH_URL", "https://ngw.devices.sberbank.ru:9443/api/v2/oauth")
        self.gigachat_ca_bundle = g("GIGACHAT_CA_BUNDLE", "")
        self.gigachat_verify_ssl = g("GIGACHAT_VERIFY_SSL", "true").lower() not in ("0", "false", "no")
        self.tokens = {}
        for pair in g("NIMBUS_TOKENS", "").split(","):
            if "=" in pair:
                user, tok = pair.split("=", 1)
                self.tokens[tok.strip()] = user.strip()
        self.allow_test_overrides = g("ALLOW_TEST_OVERRIDES", "0") == "1"
        self.otlp_url = g("OTLP_HTTP_URL", "")
        self.port = int(g("PORT", "8080"))
        self.host = g("HOST", "0.0.0.0")

    def identities(self) -> dict:
        state = json.loads((self.data_dir / "service_state.json").read_text(encoding="utf-8"))
        return {i["user_id"]: i for i in state["identities"]}
