"""
database.py — DuckDB ingestion and query engine.

Uses a single persistent connection protected by a threading.Lock so that
concurrent Dash callbacks (which all fire simultaneously after upload) never
race each other for the file lock.
"""
from __future__ import annotations
import threading
import duckdb
import pandas as pd
import uuid
import os

DB_DIR = "db"
os.makedirs(DB_DIR, exist_ok=True)
DB_PATH = os.path.join(DB_DIR, "clinical_cohorts.duckdb")

_lock = threading.Lock()
_conn: duckdb.DuckDBPyConnection | None = None


def _get_conn() -> duckdb.DuckDBPyConnection:
    """Return (or create) the shared persistent DuckDB connection."""
    global _conn
    if _conn is None:
        _conn = duckdb.connect(DB_PATH)
    return _conn


def _list_cohort_tables() -> list[str]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'main' AND table_name LIKE 'cohort_%'"
    ).fetchall()
    return [r[0] for r in rows]


def purge_old_cohorts(keep: int = 5) -> None:
    """Drop all but the most recent `keep` cohort tables."""
    with _lock:
        tables = _list_cohort_tables()
        to_drop = tables[:-keep] if len(tables) > keep else []
        conn = _get_conn()
        for t in to_drop:
            conn.execute(f'DROP TABLE IF EXISTS "{t}"')


def ingest_cohort(df: pd.DataFrame) -> str:
    """
    Load a DataFrame into DuckDB and return a unique table_id.
    Also purges old tables to prevent unbounded growth.
    """
    table_id = "cohort_" + str(uuid.uuid4()).replace("-", "_")
    with _lock:
        conn = _get_conn()
        conn.execute(f'CREATE TABLE "{table_id}" AS SELECT * FROM df')
        # Purge inside the same lock so no reader can sneak in mid-purge
        tables = _list_cohort_tables()
        to_drop = tables[:-5] if len(tables) > 5 else []
        for t in to_drop:
            conn.execute(f'DROP TABLE IF EXISTS "{t}"')
    return table_id


def get_cohort_columns(table_id: str) -> list[str]:
    """Return column names for a cohort table without fetching any data."""
    if not table_id:
        return []
    with _lock:
        try:
            rows = _get_conn().execute(
                "SELECT column_name FROM information_schema.columns "
                f"WHERE table_name = '{table_id}' ORDER BY ordinal_position"
            ).fetchall()
            return [r[0] for r in rows]
        except Exception as e:
            print(f"[DB] get_cohort_columns error: {e}")
            return []


def get_cohort_data(table_id: str, columns: list[str] | None = None) -> pd.DataFrame:
    """
    Retrieve cohort data from DuckDB.

    Pass `columns` to fetch only what a callback needs — important for
    datasets with 10k+ columns where SELECT * is expensive.
    """
    if not table_id:
        return pd.DataFrame()

    with _lock:
        try:
            conn = _get_conn()
            if columns:
                existing = {r[0] for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    f"WHERE table_name = '{table_id}'"
                ).fetchall()}
                safe_cols = [c for c in columns if c in existing]
                if not safe_cols:
                    return pd.DataFrame()
                cols_sql = ", ".join(f'"{c}"' for c in safe_cols)
                query = f'SELECT {cols_sql} FROM "{table_id}"'
            else:
                query = f'SELECT * FROM "{table_id}"'
            return conn.execute(query).df()
        except Exception as e:
            print(f"[DB] get_cohort_data error: {e}")
            return pd.DataFrame()
