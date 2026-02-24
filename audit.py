import sqlite3
from datetime import datetime
from typing import List

DB_PATH = "audit.db"

def init_audit_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS audit_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT,
        user_role TEXT,
        query TEXT,
        retrieved_docs TEXT
    )
    """)
    conn.commit()
    conn.close()

def log_query(user_role: str, query: str, retrieved_docs: List[str]):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO audit_logs (ts, user_role, query, retrieved_docs) VALUES (?, ?, ?, ?)",
        (datetime.utcnow().isoformat(), user_role, query, ", ".join(retrieved_docs))
    )
    conn.commit()
    conn.close()

def read_recent_logs(limit: int = 50):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT ts, user_role, query, retrieved_docs FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    conn.close()
    return rows