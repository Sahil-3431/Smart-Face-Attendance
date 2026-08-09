import sqlite3
from datetime import datetime

conn = sqlite3.connect(
    "data/attendance.db"
)

today = datetime.now().strftime(
    "%Y-%m-%d"
)

cursor = conn.cursor()

cursor.execute(
    "DELETE FROM attendance WHERE date = ?",
    (today,)
)

conn.commit()

print(
    "Deleted today's attendance:",
    cursor.rowcount
)

conn.close()