import os
import httpx
from fastapi import FastAPI, HTTPException
from nimbus.storage.db import check_database

app = FastAPI(title="NimbusDesk Agent API", version="0.1.0")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest")

@app.get("/health")
async def health():
    try:
        db_ok = check_database()
    except Exception:
        db_ok = False

    ollama_ok = False
    available_models = []
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            response.raise_for_status()
            payload = response.json()
            available_models = [item.get("name") for item in payload.get("models", [])]
            ollama_ok = True
    except Exception:
        pass

    result = {
        "status": "ok" if db_ok and ollama_ok else "degraded",
        "service": "agent",
        "database": "ok" if db_ok else "error",
        "llm": {
            "status": "ok" if ollama_ok and LLM_MODEL in available_models else "error",
            "backend": "ollama",
            "model": LLM_MODEL,
        },
        "embedder": {
            "status": "ok" if ollama_ok and EMBEDDING_MODEL in available_models else "error",
            "model": EMBEDDING_MODEL,
        },
        "ollama_models": available_models,
    }
    if result["status"] != "ok":
        raise HTTPException(status_code=503, detail=result)
    return result
