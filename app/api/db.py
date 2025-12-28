import os
import sqlite3
import time
from typing import Any, Dict


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection):
    sql_path = os.path.join(PROJECT_ROOT, "sql", "001_init.sql")
    conn.executescript(open(sql_path).read())
    conn.commit()


def row_to_dict(row) -> Dict[str, Any]:
    return dict(row) if row else {}


def now() -> float:
    return time.time()
