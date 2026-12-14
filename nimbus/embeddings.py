"""Эмбеддеры. HashEmbedder — детерминированный офлайн-режим (тесты, запуск без ключа); GigaChat — рабочий режим."""
import hashlib
import math
import re

from .gigachat import GigaChatAuth, GigaChatEmbeddings

_WORD = re.compile(r"[\w\-]+", re.UNICODE)


class HashEmbedder:
    """Хэширование символьных n-грамм и слов в вектор фиксированной длины (знаковое). Не семантическая модель."""

    def __init__(self, dim=512):
        self.dim, self.id = dim, f"hash-{dim}-v1"

    def _feats(self, text):
        t = text.lower()
        words = _WORD.findall(t)
        for w in words:
            yield "w:" + w, 1.0
            if len(w) > 4:
                yield "s:" + w[:5], 0.7
            padded = f"^{w}$"
            for n in (3, 4):
                for i in range(len(padded) - n + 1):
                    yield f"c{n}:" + padded[i:i + n], 0.35

    def embed(self, texts, timeout=None):
        out = []
        for text in texts:
            v = [0.0] * self.dim
            for feat, w in self._feats(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
                v[h % self.dim] += w if (h >> 40) & 1 else -w
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out


def make_embedder(settings, cfg, redactor=None, auth=None):
    provider = settings.embeddings_provider or cfg.section("embeddings").get("provider", "auto")
    if provider == "auto":
        provider = "gigachat" if settings.gigachat_credentials else "hash"
    if provider == "hash":
        return HashEmbedder()
    if provider == "gigachat":
        return GigaChatEmbeddings(settings, auth or GigaChatAuth(settings, redactor))
    raise ValueError(f"unknown embeddings provider {provider}")
