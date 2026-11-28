import os
if __package__:
    from .db import get_connection
    from .account_security import EMAIL, hash_password, install_schema
else:
    # Support the historical "python model/models.py" setup command.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model.db import get_connection
    from model.account_security import EMAIL, hash_password, install_schema


def create_tables():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        role TEXT NOT NULL CHECK(role IN ('Admin', 'Security Operator', 'Security Field')),
        phone TEXT UNIQUE,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS cameras (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        source TEXT,
        camera_type TEXT,
        status TEXT DEFAULT 'unchecked',
        is_active INTEGER DEFAULT 1,
        last_seen TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        level INTEGER NOT NULL,
        threat_level TEXT DEFAULT 'Low',
        false_positive INTEGER DEFAULT 0,
        status TEXT DEFAULT 'Active',
        snapshot_path TEXT,
        clip_path TEXT,
        reason TEXT,
        camera_id INTEGER,
        created_at TEXT DEFAULT (datetime('now', '+3 hours')),
        FOREIGN KEY (camera_id) REFERENCES cameras(id)
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS sms_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        alert_id INTEGER,
        user_id INTEGER,
        message TEXT,
        sent_at TEXT DEFAULT (datetime('now', '+3 hours')),
        FOREIGN KEY (alert_id) REFERENCES alerts(id),
        FOREIGN KEY (user_id) REFERENCES users(id)
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS reset_tokens (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        token TEXT,
        expires_at TEXT,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS recordings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        camera_id INTEGER,
        video_path TEXT,
        created_at TEXT DEFAULT (datetime('now', '+3 hours')),
        FOREIGN KEY (camera_id) REFERENCES cameras(id)
    )
    """)

    install_schema(conn)
    conn.commit()
    conn.close()


def init_defaults():
    conn = get_connection()
    conn.execute("BEGIN IMMEDIATE")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM users WHERE role = 'Admin'")
    admin = cursor.fetchone()

    if not admin:
        email = os.environ.get('EYECEPT_BOOTSTRAP_EMAIL', '')
        password = os.environ.get('EYECEPT_BOOTSTRAP_PASSWORD', '')
        if not EMAIL.fullmatch(email):
            conn.close()
            raise ValueError('Set EYECEPT_BOOTSTRAP_EMAIL to a valid Eyecept administrator email.')
        try:
            encoded = hash_password(password)
        except ValueError:
            conn.close()
            raise
        cursor.execute("INSERT INTO users(name,email,password,role) VALUES(?,?,?,'Admin')",
                       ('Eyecept admins', email, encoded))

    cursor.execute("SELECT * FROM cameras")
    cam = cursor.fetchone()

    if not cam:
        cursor.execute(
            """
            INSERT INTO cameras (
                name,
                source,
                camera_type,
                status
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                "Main Camera",
                "",
                "ip",
                "unchecked",
            ),
        )

    conn.commit()
    conn.close()


if __name__ == "__main__":
    create_tables()
    init_defaults()
    print("DB Ready")
