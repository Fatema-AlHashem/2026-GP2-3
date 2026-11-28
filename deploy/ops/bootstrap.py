"""Initialize an empty staged DB, retaining existing accounts and camera records."""
from contextlib import closing
from getpass import getpass
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from model import db, models

if __name__ == "__main__":
    if not os.getenv("EYECEPT_DATABASE_PATH"):
        sys.exit("Specify the staged EYECEPT_DATABASE_PATH")
    models.create_tables()
    with closing(db.get_connection()) as conn:
        exists = conn.execute("SELECT 1 FROM users WHERE role='Admin' LIMIT 1").fetchone()
    if exists:
        sys.exit("An administrator already exists. Existing accounts have been retained.")
    os.environ["EYECEPT_BOOTSTRAP_EMAIL"] = input("Initial administrator email: ").strip()
    os.environ["EYECEPT_BOOTSTRAP_PASSWORD"] = getpass("Initial administrator password: ")
    models.init_defaults()
    print("Database initialized.")
