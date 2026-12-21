import sqlite3
import hashlib
import secrets

DB_NAME = "studymate.db"


def get_connection():
    return sqlite3.connect(DB_NAME)


def hash_password(password, salt=None):
    if salt is None:
        salt = secrets.token_hex(16)
    hashed = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), salt.encode(), 200000
    ).hex()
    return salt + ":" + hashed


def verify_password(password, stored):
    salt, original_hash = stored.split(":", 1)
    new_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), salt.encode(), 200000
    ).hex()
    return secrets.compare_digest(new_hash, original_hash)


def create_tables():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT, question TEXT, answer TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS saved_notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT, title TEXT, content TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def register_user(name, email, password):
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
            (name, email, hash_password(password))
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def login_user(email, password):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name, password FROM users WHERE email = ?", (email,))
    user = cursor.fetchone()
    conn.close()
    if user and verify_password(password, user[1]):
        return user[0]
    return None


def email_exists(email):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT 1 FROM users WHERE email = ?", (email,))
    exists = cursor.fetchone() is not None
    conn.close()
    return exists


def update_password(email, new_password):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE users SET password = ? WHERE email = ?",
        (hash_password(new_password), email)
    )
    updated = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return updated


def save_chat(email, question, answer):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO chat_history (email, question, answer) VALUES (?, ?, ?)",
        (email, question, answer)
    )
    conn.commit()
    conn.close()


def get_chat_history(email):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT question, answer, created_at FROM chat_history WHERE email = ? ORDER BY id DESC",
        (email,)
    )
    data = cursor.fetchall()
    conn.close()
    return data


def save_note(email, title, content):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO saved_notes (email, title, content) VALUES (?, ?, ?)",
        (email, title, content)
    )
    conn.commit()
    conn.close()


def get_saved_notes(email):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT title, content, created_at FROM saved_notes WHERE email = ? ORDER BY id DESC",
        (email,)
    )
    data = cursor.fetchall()
    conn.close()
    return data


create_tables() 