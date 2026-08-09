import sqlite3
from datetime import datetime
from config import (
    DATA_DIR,
    DATABASE_PATH
)

# =====================================================
# CONNECTION
# =====================================================

def get_connection():
    DATA_DIR.mkdir(parents=True,exist_ok=True)
    return sqlite3.connect(str(DATABASE_PATH),timeout=10)

# =====================================================
# INITIALIZE DATABASE
# =====================================================

def init_database():
    DATA_DIR.mkdir(parents=True,exist_ok=True)
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            department TEXT,
            embedding BLOB NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT NOT NULL,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            status TEXT DEFAULT 'Present',
            UNIQUE(person_id, date)
        )
    """)
    conn.commit()
    conn.close()

# =====================================================
# PERSON EXISTS
# =====================================================

def person_exists(person_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id
        FROM people
        WHERE person_id = ?
    """, (person_id,))

    result = cursor.fetchone()
    conn.close()
    return result is not None

# =====================================================
# ADD PERSON
# =====================================================

def add_person(person_id,name,department,embedding):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO people
        (
            person_id,
            name,
            department,
            embedding,
            created_at
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        person_id,
        name,
        department,
        embedding,
        datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    ))
    conn.commit()
    conn.close()

# =====================================================
# GET PEOPLE
# =====================================================

def get_people():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT
            id,
            person_id,
            name,
            department,
            embedding,
            created_at
        FROM people
        ORDER BY name
    """)
    rows = cursor.fetchall()
    conn.close()
    return rows


# =====================================================
# IS PRESENT TODAY
# =====================================================

def is_present_today(person_id):
    from datetime import datetime
    today = datetime.now().strftime("%Y-%m-%d")
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id
        FROM attendance
        WHERE person_id = ?
        AND date = ?
    """, (
        person_id,
        today
    ))
    result = cursor.fetchone()
    conn.close()
    return result is not None

# =====================================================
# MARK ATTENDANCE
# =====================================================

def mark_attendance(person_id, name):
    from datetime import datetime
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id
        FROM attendance
        WHERE person_id = ?
        AND date = ?
    """, (
        person_id,
        today
    ))
    existing = cursor.fetchone()

    # =========================================
    # ALREADY PRESENT
    # =========================================

    if existing:
        conn.close()
        return "EXISTING"

    # =========================================
    # FIRST TIME TODAY
    # =========================================

    cursor.execute("""
        INSERT INTO attendance
        (
            person_id,
            name,
            date,
            time,
            status
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        person_id,
        name,
        today,
        current_time,
        "Present"
    ))
    conn.commit()
    conn.close()
    return "NEW"

# =====================================================
# GET ATTENDANCE
# =====================================================

def get_attendance():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT
            person_id,
            name,
            date,
            time,
            status
        FROM attendance
        ORDER BY date DESC, time DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return rows