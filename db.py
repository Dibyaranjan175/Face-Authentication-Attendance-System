import sqlite3
from datetime import datetime, date
from pathlib import Path

DB_PATH = Path(__file__).parent / "attendance.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            date TEXT NOT NULL,
            punch_in TEXT,
            punch_out TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id),
            UNIQUE(user_id, date)
        )
        """
    )

    conn.commit()
    conn.close()


def get_or_create_user(name: str) -> int:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT id FROM users WHERE name = ?", (name,))
    row = cur.fetchone()
    if row:
        user_id = row["id"]
    else:
        cur.execute("INSERT INTO users (name) VALUES (?)", (name,))
        conn.commit()
        user_id = cur.lastrowid

    conn.close()
    return user_id


def get_today_record(user_id: int):
    conn = get_connection()
    cur = conn.cursor()
    today = date.today().isoformat()
    cur.execute(
        "SELECT * FROM attendance WHERE user_id = ? AND date = ?", (user_id, today)
    )
    row = cur.fetchone()
    conn.close()
    return row


def punch_in(user_id: int) -> None:
    conn = get_connection()
    cur = conn.cursor()
    today = date.today().isoformat()
    now = datetime.now().strftime("%H:%M:%S")

    cur.execute(
        """
        INSERT OR IGNORE INTO attendance (user_id, date, punch_in)
        VALUES (?, ?, ?)
        """,
        (user_id, today, now),
    )

    cur.execute(
        """
        UPDATE attendance
        SET punch_in = COALESCE(punch_in, ?)
        WHERE user_id = ? AND date = ?
        """,
        (now, user_id, today),
    )

    conn.commit()
    conn.close()


def punch_out(user_id: int) -> None:
    conn = get_connection()
    cur = conn.cursor()
    today = date.today().isoformat()
    now = datetime.now().strftime("%H:%M:%S")

    cur.execute(
        """
        UPDATE attendance
        SET punch_out = ?
        WHERE user_id = ? AND date = ?
        """,
        (now, user_id, today),
    )

    conn.commit()
    conn.close()