"""Тонкий слой доступа к БД: PostgreSQL (psycopg 3) в работе, SQLite — для тестов без внешних сервисов.
SQL пишется с плейсхолдерами '?' и конвертируется под диалект."""
import queue
import sqlite3
import threading
from contextlib import contextmanager

from .schema import STATEMENTS


class DB:
    def __init__(self, url: str):
        self.url = url
        self.is_pg = not url.startswith("sqlite:")
        if self.is_pg:
            import psycopg  # noqa: F401  (импорт отложен: тестам он не нужен)
            self._pg_pool = queue.Queue()
            self._pg_size = 0
            self._pg_lock = threading.Lock()
            self._pg_max = 24
        else:
            path = url[len("sqlite:///"):] if url.startswith("sqlite:///") else ":memory:"
            self._lock = threading.RLock()
            self._conn = sqlite3.connect(path or ":memory:", check_same_thread=False, isolation_level=None, timeout=30)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL" if path not in ("", ":memory:") else "PRAGMA journal_mode=MEMORY")
            self._conn.execute("PRAGMA busy_timeout=30000")

    # --- PostgreSQL pool -------------------------------------------------
    def _pg_get(self):
        import psycopg
        from psycopg.rows import dict_row
        try:
            return self._pg_pool.get_nowait()
        except queue.Empty:
            pass
        with self._pg_lock:
            if self._pg_size < self._pg_max:
                self._pg_size += 1
                try:
                    return psycopg.connect(self.url, row_factory=dict_row, autocommit=True, connect_timeout=5)
                except Exception:
                    self._pg_size -= 1
                    raise
        return self._pg_pool.get(timeout=30)

    def _pg_put(self, conn, broken=False):
        if broken or conn.closed:
            with self._pg_lock:
                self._pg_size -= 1
            try:
                conn.close()
            except Exception:
                pass
        else:
            self._pg_pool.put(conn)

    @staticmethod
    def _sql(sql, is_pg):
        return sql.replace("?", "%s") if is_pg else sql

    # --- публичный API ---------------------------------------------------
    def query(self, sql, params=()):
        if self.is_pg:
            conn = self._pg_get()
            broken = False
            try:
                return [dict(r) for r in conn.execute(self._sql(sql, True), params).fetchall()]
            except Exception as e:
                broken = getattr(e, "__class__", None).__name__ == "OperationalError"
                raise
            finally:
                self._pg_put(conn, broken)
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def one(self, sql, params=()):
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def execute(self, sql, params=()) -> int:
        if self.is_pg:
            conn = self._pg_get()
            broken = False
            try:
                return conn.execute(self._sql(sql, True), params).rowcount
            except Exception as e:
                broken = e.__class__.__name__ == "OperationalError"
                raise
            finally:
                self._pg_put(conn, broken)
        with self._lock:
            return self._conn.execute(sql, params).rowcount

    @contextmanager
    def tx(self):
        """Транзакция: все операции внутри блока атомарны."""
        if self.is_pg:
            conn = self._pg_get()
            broken = False
            conn.autocommit = False
            try:
                yield _Tx(conn, True)
                conn.commit()
            except Exception as e:
                broken = e.__class__.__name__ == "OperationalError"
                try:
                    conn.rollback()
                except Exception:
                    broken = True
                raise
            finally:
                try:
                    conn.autocommit = True
                except Exception:
                    broken = True
                self._pg_put(conn, broken)
        else:
            with self._lock:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    yield _Tx(self._conn, False)
                    self._conn.execute("COMMIT")
                except Exception:
                    self._conn.execute("ROLLBACK")
                    raise

    def init_schema(self):
        if self.is_pg:
            conn = self._pg_get()
            try:
                conn.execute("SELECT pg_advisory_lock(7301)")
                for st in STATEMENTS:
                    conn.execute(st)
                conn.execute("SELECT pg_advisory_unlock(7301)")
            finally:
                self._pg_put(conn)
        else:
            with self._lock:
                for st in STATEMENTS:
                    self._conn.execute(st)

    def ping(self):
        self.query("SELECT 1 AS ok")
        return True


class _Tx:
    def __init__(self, conn, is_pg):
        self._c, self._pg = conn, is_pg

    def query(self, sql, params=()):
        if self._pg:
            return [dict(r) for r in self._c.execute(DB._sql(sql, True), params).fetchall()]
        return [dict(r) for r in self._c.execute(sql, params).fetchall()]

    def one(self, sql, params=()):
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def execute(self, sql, params=()) -> int:
        return self._c.execute(DB._sql(sql, self._pg), params).rowcount
