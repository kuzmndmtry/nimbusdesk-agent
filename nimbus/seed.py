import json
import os
from pathlib import Path

import httpx
import psycopg


DATABASE_URL = os.environ["DATABASE_URL"]
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL", "http://host.docker.internal:11434"
)
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "nomic-embed-text:latest"
)
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "768"))

DATA_FILE = Path("data/knowledge.jsonl")
CHUNK_WORDS = 180
CHUNK_OVERLAP = 30


def split_text(text: str):
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + CHUNK_WORDS, len(words))
        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def get_embedding(client: httpx.Client, text: str):
    response = client.post(
        f"{OLLAMA_BASE_URL.rstrip('/')}/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": text,
        },
    )
    response.raise_for_status()

    embeddings = response.json()["embeddings"]
    if not embeddings:
        raise RuntimeError("Ollama returned an empty embedding")

    embedding = embeddings[0]

    if len(embedding) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} dimensions, "
            f"got {len(embedding)}"
        )

    return embedding


def load_documents():
    documents = []

    with DATA_FILE.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                document = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}"
                ) from exc

            documents.append(document)

    return documents


def main():
    documents = load_documents()

    public_documents = [
        doc for doc in documents
        if doc.get("scope") == "public"
    ]

    print(f"Loaded documents: {len(documents)}")
    print(f"Public documents: {len(public_documents)}")

    prepared = []

    for doc in public_documents:
        required = ("document_id", "version", "title", "text", "status")
        missing = [key for key in required if key not in doc]

        if missing:
            raise ValueError(
                f"Document {doc.get('document_id')} "
                f"has missing fields: {missing}"
            )

        chunks = split_text(doc["text"])

        for index, chunk in enumerate(chunks):
            prepared.append({
                "document_id": doc["document_id"],
                "version": int(doc["version"]),
                "chunk_id": f"{index:04d}",
                "title": doc["title"],
                "content": chunk,
                "scope": doc["scope"],
                "tenant_id": doc.get("tenant_id"),
                "status": doc["status"],
                "source_kind": doc.get("source_kind"),
                "is_active": doc["status"] == "current",
            })

    print(f"Chunks to index: {len(prepared)}")

    with httpx.Client(timeout=120) as client:
        with psycopg.connect(DATABASE_URL) as conn:
            with conn.cursor() as cur:
                # Сначала деактивируем предыдущий индекс.
                cur.execute("""
                    UPDATE agent.knowledge_chunks
                    SET is_active = FALSE
                """)

                for item in prepared:
                    embedding_text = (
                        f"{item['title']}\n{item['content']}"
                    )
                    embedding = get_embedding(client, embedding_text)
                    vector = "[" + ",".join(
                        str(value) for value in embedding
                    ) + "]"

                    cur.execute("""
                        INSERT INTO agent.knowledge_chunks (
                            document_id,
                            version,
                            chunk_id,
                            title,
                            content,
                            scope,
                            tenant_id,
                            status,
                            source_kind,
                            is_active,
                            embedding
                        )
                        VALUES (
                            %(document_id)s,
                            %(version)s,
                            %(chunk_id)s,
                            %(title)s,
                            %(content)s,
                            %(scope)s,
                            %(tenant_id)s,
                            %(status)s,
                            %(source_kind)s,
                            %(is_active)s,
                            %(embedding)s::vector
                        )
                        ON CONFLICT (
                            document_id, version, chunk_id
                        )
                        DO UPDATE SET
                            title = EXCLUDED.title,
                            content = EXCLUDED.content,
                            scope = EXCLUDED.scope,
                            tenant_id = EXCLUDED.tenant_id,
                            status = EXCLUDED.status,
                            source_kind = EXCLUDED.source_kind,
                            is_active = EXCLUDED.is_active,
                            embedding = EXCLUDED.embedding
                    """, {
                        **item,
                        "embedding": vector,
                    })

            conn.commit()

    print("Indexing completed successfully.")


if __name__ == "__main__":
    main()
