import os
import psycopg

DATABASE_URL = os.environ["DATABASE_URL"]

def check_database() -> bool:
    with psycopg.connect(DATABASE_URL, connect_timeout=3) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            return cur.fetchone() == (1,)
