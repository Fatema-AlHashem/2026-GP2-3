import sqlite3
import os
import threading

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.environ.get("EYECEPT_DATABASE_PATH", os.path.join(BASE_DIR, "eyecept.db"))

_journal_lock = threading.Lock()


def get_connection():
    conn = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    try:
        # Two first-time connections cannot both upgrade a new database to WAL.
        with _journal_lock:
            if conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                conn.execute("PRAGMA journal_mode=WAL").fetchone()
        return conn
    except sqlite3.Error:
        conn.close()
        raise
