from fastapi import FastAPI, HTTPException
from nimbus.storage.db import check_database

app = FastAPI(title="NimbusDesk Domain API", version="0.1.0")

@app.get("/health")
def health():
    try:
        db_ok = check_database()
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"database": "error", "reason": str(exc)})
    return {"status": "ok", "service": "domain", "database": "ok" if db_ok else "error"}
