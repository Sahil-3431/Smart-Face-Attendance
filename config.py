from pathlib import Path

# ==============================
# PROJECT PATHS
# ==============================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
DATABASE_PATH = DATA_DIR / "attendance.db"
YUNET_MODEL = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = MODEL_DIR / "face_recognition_sface_2021dec.onnx"


# ==============================
# FACE SETTINGS
# ==============================

FACE_CONFIDENCE = 0.90

# SFace cosine similarity threshold
# Higher = stricter recognition
FACE_MATCH_THRESHOLD = 0.363


# ==============================
# APP SETTINGS
# ==============================

APP_TITLE = "Smart Face Recognition Attendance"
APP_ICON = "👤"
DEVELOPER_NAME = "Sahil Khan"