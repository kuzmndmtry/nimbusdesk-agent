
import os
import re

import httpx
import psycopg


DATABASE_URL = os.environ["DATABASE_URL"]
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://host.docker.internal:11434"
)
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "nomic-embed-text:latest"
)
TOP_K = 5

# baseline — обычный векторный поиск.
# candidate — векторный поиск с лексическим бонусом.
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "baseline")
LEXICAL_WEIGHT = float(os.getenv("LEXICAL_WEIGHT", "0.15"))


def embed_text(text: str) -> list[float]:
    response = httpx.post(
        f"{OLLAMA_BASE_URL.rstrip('/')}/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": text,
        },
        timeout=120,
    )
    response.raise_for_status()

    embeddings = response.json()["embeddings"]

    if not embeddings:
        raise RuntimeError("Empty embedding returned by Ollama")

    embedding = embeddings[0]

    if len(embedding) != 768:
        raise ValueError(
            f"Expected 768 dimensions, got {len(embedding)}"
        )

    return embedding


def lexical_score(query: str, content: str) -> float:
    query_words = set(re.findall(r"\w+", query.lower()))
    content_words = set(re.findall(r"\w+", content.lower()))

    if not query_words:
        return 0.0

    return len(query_words & content_words) / len(query_words)


def search_knowledge(query: str, top_k: int = TOP_K) -> list[dict]:
    if not query or not query.strip():
        raise ValueError("Query must not be empty")

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20")

    if RETRIEVAL_MODE not in ("baseline", "candidate"):
        raise ValueError("RETRIEVAL_MODE must be baseline or candidate")

    embedding = embed_text(query)
    vector = "[" + ",".join(str(x) for x in embedding) + "]"

    # Получаем расширенный набор кандидатов.
    candidate_limit = min(top_k * 3, 60)

    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    document_id,
                    version,
                    chunk_id,
                    title,
                    content,
                    1 - (embedding <=> %s::vector) AS similarity
                FROM agent.knowledge_chunks
                WHERE scope = 'public'
                  AND status = 'current'
                  AND is_active = TRUE
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vector, vector, candidate_limit),
            )

            rows = cur.fetchall()

    documents = [
        {
            "document_id": row[0],
            "version": row[1],
            "chunk_id": row[2],
            "title": row[3],
            "content": row[4],
            "similarity": float(row[5]),
        }
        for row in rows
    ]

    if RETRIEVAL_MODE == "candidate":
        for doc in documents:
            doc["lexical_score"] = lexical_score(
                query,
                doc["title"] + " " + doc["content"],
            )
            doc["final_score"] = (
                doc["similarity"]
                + LEXICAL_WEIGHT * doc["lexical_score"]
            )

        documents.sort(
            key=lambda doc: doc["final_score"],
            reverse=True,
        )

    return documents[:top_k]
