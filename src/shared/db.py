"""Northwind SQLite bootstrap.

DOC-VERIFY note: verified on 2026-07-14 that
https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db
resolves with HTTP 200 (content-type application/octet-stream) and, when
downloaded, is a genuine SQLite 3.x database containing the full Northwind
schema (Products, Customers, Orders, "Order Details", etc.). The primary
download path (jpwhite3/northwind-SQLite3) was used — the minimal
seeded-schema fallback described in the task brief was NOT needed.
"""

import sqlite3
import urllib.request
from pathlib import Path

from src.shared.config import DB_PATH

NORTHWIND_URL = (
    "https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db"
)


def ensure_db() -> Path:
    """Download the Northwind SQLite DB to DB_PATH if not already present."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DB_PATH.exists():
        urllib.request.urlretrieve(NORTHWIND_URL, DB_PATH)
    return DB_PATH


def list_tables() -> list[str]:
    """Return the list of table names present in the Northwind DB."""
    with sqlite3.connect(ensure_db()) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    return [r[0] for r in rows]
