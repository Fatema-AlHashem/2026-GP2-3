"""Name intervals use the alerts AUTOINCREMENT sequence, including after Clear All."""


def preserve_camera_name(conn, camera_id, new_name=None):
    """Called inside the same write transaction as a camera rename or removal."""
    row = conn.execute("SELECT name FROM cameras WHERE id = ?", (camera_id,)).fetchone()
    if not row or new_name == row[0]:
        return
    conn.execute("""
        CREATE TABLE IF NOT EXISTS analysis_camera_names (
            camera_id INTEGER NOT NULL,
            first_alert_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            PRIMARY KEY (camera_id, first_alert_id)
        )
    """)
    conn.execute("INSERT OR IGNORE INTO analysis_camera_names VALUES (?, 0, ?)",
                 (camera_id, row[0]))
    if new_name is not None:
        conn.execute("""
            INSERT INTO analysis_camera_names VALUES (
                ?, 1 + COALESCE((SELECT seq FROM sqlite_sequence WHERE name='alerts'), 0), ?
            ) ON CONFLICT(camera_id, first_alert_id) DO UPDATE SET name=excluded.name
        """, (camera_id, new_name))
