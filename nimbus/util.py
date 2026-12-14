"""Мелкие общие утилиты: время, идентификаторы, хэши, оценка токенов, маскирование секретов."""
import hashlib
import json
import math
import os
import re
import time
import uuid


def now() -> float:
    return time.time()


def new_id() -> str:
    return uuid.uuid4().hex


def canonical_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256(text) -> str:
    if not isinstance(text, bytes):
        text = text.encode("utf-8")
    return hashlib.sha256(text).hexdigest()


def est_tokens(text: str) -> int:
    """Локальная ОЦЕНКА числа токенов (для бюджета до запроса). Не равна счётчику провайдера."""
    return int(math.ceil(len(text) / 3.0)) if text else 0


def pct(values, q):
    """Перцентиль методом линейной интерполяции; None для пустого набора."""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


class Redactor:
    """Заменяет известные секреты и похожие на токены строки. Применяется ко всему, что уходит в трассы/логи."""

    BEARER = re.compile(r"(?i)(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}")

    def __init__(self, secrets=()):
        self._secrets = {s for s in secrets if s and len(s) >= 6}

    @classmethod
    def from_env(cls):
        secrets = []
        for pair in os.environ.get("NIMBUS_TOKENS", "").split(","):
            if "=" in pair:
                secrets.append(pair.split("=", 1)[1].strip())
        for var in ("GIGACHAT_CREDENTIALS", "GIGACHAT_ACCESS_TOKEN", "ADMIN_TOKEN"):
            if os.environ.get(var):
                secrets.append(os.environ[var])
        return cls(secrets)

    def add(self, secret):
        if secret and len(secret) >= 6:
            self._secrets.add(secret)

    def text(self, s: str) -> str:
        for sec in self._secrets:
            s = s.replace(sec, "[REDACTED]")
        return self.BEARER.sub(lambda m: m.group(1) + " [REDACTED]", s)

    def obj(self, o, max_len=8000):
        if isinstance(o, str):
            t = self.text(o)
            return t if len(t) <= max_len else t[:max_len] + f"...[+{len(t) - max_len} chars]"
        if isinstance(o, dict):
            return {k: ("[REDACTED]" if k.lower() in ("authorization", "token", "access_token", "credentials", "api_key") else self.obj(v, max_len)) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [self.obj(v, max_len) for v in o]
        return o
