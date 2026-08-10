import sqlite3
from datetime import datetime
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo


# =====================================================
# DATABASE PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)
DATABASE_PATH = DATA_DIR / "attendance.db"


# =====================================================
# CONNECTION
# =====================================================

def get_connection():
    conn = sqlite3.connect(
        str(DATABASE_PATH),
        check_same_thread=False
    )
    return conn


# =====================================================
# INITIALIZE DATABASE
# =====================================================

def init_database():
    conn = get_connection()
    cursor = conn.cursor()

    # ---------------------------------------------
    # PEOPLE TABLE
    # ---------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            department TEXT,
            embedding BLOB NOT NULL,
            created_at TEXT
        )
    """)

    # ---------------------------------------------
    # ATTENDANCE TABLE
    # ---------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT NOT NULL,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            status TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


# =====================================================
# CHECK PERSON ID
# =====================================================

def person_exists(person_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id
        FROM people
        WHERE person_id = ?
    """, (
        person_id,
    ))
    result = cursor.fetchone()
    conn.close()
    return result is not None


# =====================================================
# ADD PERSON
# =====================================================

def add_person(person_id,name,department,embedding):
    conn = get_connection()
    cursor = conn.cursor()
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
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
        created_at
    ))
    conn.commit()
    conn.close()


# =====================================================
# GET ALL PEOPLE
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
        ORDER BY id DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return rows


# =====================================================
# CHECK TODAY ATTENDANCE
# =====================================================

def is_present_today(person_id):
    today = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d")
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

def mark_attendance(person_id,name):
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    today = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")
    conn = get_connection()
    cursor = conn.cursor()

    # ---------------------------------------------
    # CHECK EXISTING ATTENDANCE
    # ---------------------------------------------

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

    # ---------------------------------------------
    # ALREADY PRESENT
    # ---------------------------------------------

    if existing is not None:
        conn.close()
        return "EXISTING"

    # ---------------------------------------------
    # NEW ATTENDANCE
    # ---------------------------------------------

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


# =====================================================
# DELETE PERSON
# =====================================================

def delete_person(person_id):
    conn = get_connection()
    cursor = conn.cursor()

    # ---------------------------------------------
    # DELETE ATTENDANCE FIRST
    # ---------------------------------------------

    cursor.execute("""
        DELETE FROM attendance
        WHERE person_id = ?
    """, (
        person_id,
    ))

    # ---------------------------------------------
    # DELETE PERSON
    # ---------------------------------------------

    cursor.execute("""
        DELETE FROM people
        WHERE person_id = ?
    """, (
        person_id,
    ))
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted > 0

# =====================================================
# DELETE ONE ATTENDANCE
# =====================================================

def delete_attendance(person_id,date):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        DELETE FROM attendance
        WHERE person_id = ?
        AND date = ?
    """, (
        person_id,
        date
    ))
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted > 0

# =====================================================
# DELETE ALL ATTENDANCE
# =====================================================

def clear_all_attendance():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""DELETE FROM attendance""")
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted