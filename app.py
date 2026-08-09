import streamlit as st
import pandas as pd
import cv2
from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode
)
from config import (
    APP_TITLE,
    APP_ICON,
    DEVELOPER_NAME
)
from database import (
    init_database,
    add_person,
    get_people,
    person_exists,
    get_attendance,
    is_present_today
)
from face_engine import (
    load_models,
    detect_faces,
    get_embedding,
    find_registered_person
)
from utils import (
    embedding_to_bytes,
    draw_face_box
)
from webcam import (
    RegistrationProcessor,
    AttendanceProcessor,
    latest_frame,
    frame_lock
)

# =====================================================
# PAGE
# =====================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide"
)

# =====================================================
# DATABASE
# =====================================================

init_database()

# =====================================================
# LOAD MODELS
# =====================================================

@st.cache_resource
def load_face_models():
    return load_models()

detector, recognizer = load_face_models()

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("👤 Smart Attendance")
menu = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "👤 Register Person",
        "📸 Live Attendance",
        "📋 Attendance Records",
        "👥 Registered People"
    ]
)
st.sidebar.divider()
st.sidebar.caption(f"Developed by {DEVELOPER_NAME}")

# =====================================================
# DASHBOARD
# =====================================================

if menu == "🏠 Dashboard":
    st.title("🤖 Smart Face Recognition Attendance")
    st.write("AI-powered automatic attendance system")
    st.divider()
    people = get_people()
    attendance = get_attendance()
    today = pd.Timestamp.now().strftime("%Y-%m-%d")
    today_attendance = [
        row for row in attendance
        if row[2] == today
    ]
    col1, col2, col3 = st.columns(3)
    col1.metric("Registered People",len(people))
    col2.metric("Today's Present",len(today_attendance))
    col3.metric("Total Attendance",len(attendance))
    st.divider()
    if attendance:
        df = pd.DataFrame(
            attendance,
            columns=[
                "Person ID",
                "Name",
                "Date",
                "Time",
                "Status"
            ]
        )
        st.subheader("Recent Attendance")
        st.dataframe(
            df.head(20),
            use_container_width=True,
            hide_index=True
        )

# =====================================================
# REGISTER PERSON
# =====================================================

elif menu == "👤 Register Person":
    st.title("👤 Register New Person")
    st.write("Enter person details and capture one clear face.")

    col1, col2 = st.columns([1, 1.5])

    # =================================================
    # PERSON DETAILS
    # =================================================

    with col1:
        person_id = st.text_input("Person ID",placeholder="STU001")
        name = st.text_input("Full Name",placeholder="Enter your Nmae")
        department = st.text_input("Department",placeholder="Your Department")

    # =================================================
    # LIVE CAMERA
    # =================================================

    with col2:
        st.subheader("📷 Live Webcam")
        webrtc_streamer(
            key="register",
            mode=WebRtcMode.SENDRECV,
            media_stream_constraints={
                "video": True,
                "audio": False
            },
            video_processor_factory=(
                RegistrationProcessor
            ),
            async_processing=True
        )
    st.divider()

    # =================================================
    # CAPTURE FACE
    # =================================================

    if st.button("📸 Capture Current Face",type="primary",use_container_width=True):
        with frame_lock:
            if latest_frame is None:
                captured = None
            else:
                captured = latest_frame.copy()
        if captured is None:
            st.error(
                "❌ Camera start nahi hua. "
                "Pehle START button dabao."
            )
        else:
            faces = detect_faces(detector,captured)

            # -----------------------------------------
            # NO FACE
            # -----------------------------------------

            if len(faces) == 0:
                st.error("❌ Face detect nahi hua.")

            # -----------------------------------------
            # MULTIPLE FACES
            # -----------------------------------------

            elif len(faces) > 1:
                st.error(
                    "❌ Multiple faces detected. "
                    "Sirf ek person camera ke saamne ho."
                )

            # -----------------------------------------
            # ONE FACE
            # -----------------------------------------

            else:
                face = faces[0]

                # -------------------------------------
                # CREATE EMBEDDING
                # -------------------------------------

                embedding = get_embedding(
                    recognizer,
                    captured,
                    face
                )

                # -------------------------------------
                # CHECK EXISTING FACE
                # -------------------------------------

                people = get_people()
                existing_person = (
                    find_registered_person(
                        recognizer,
                        embedding,
                        people
                    )
                )
                preview = captured.copy()

                # =====================================
                # FACE ALREADY REGISTERED
                # =====================================

                if existing_person:
                    existing_name = (existing_person["name"])
                    existing_id = (existing_person["person_id"])
                    label = (
                        f"ALREADY REGISTERED: "
                        f"{existing_name}"
                    )
                    preview = draw_face_box(
                        preview,
                        face,
                        label,
                        False
                    )
                    preview = cv2.cvtColor(preview,cv2.COLOR_BGR2RGB)
                    st.image(
                        preview,
                        caption="Face Already Registered",
                        use_container_width=True
                    )
                    st.error(
                        f"⚠️ This face is already registered "
                        f"as {existing_name} "
                        f"({existing_id})."
                    )
                    st.warning(
                        "Is person ko dobara register "
                        "nahi kiya ja sakta."
                    )

                    # Important:
                    # Don't save this face
                    st.session_state["captured_face"] = None
                    st.session_state["captured_face_data"] = None

                # =====================================
                # NEW FACE
                # =====================================

                else:
                    label = "NEW FACE - READY TO REGISTER"
                    preview = draw_face_box(
                        preview,
                        face,
                        label,
                        True
                    )

                    preview = cv2.cvtColor(preview,cv2.COLOR_BGR2RGB)
                    st.image(
                        preview,
                        caption="New Face Detected",
                        use_container_width=True
                    )
                    st.success("✅ This face is not registered.")

                    # Save captured frame

                    st.session_state["captured_face"] = captured
                    st.session_state["captured_face_data"] = face

                    # Save embedding
                    st.session_state["captured_embedding"] = embedding

    # =================================================
    # REGISTER BUTTON
    # =================================================

    captured_face = st.session_state.get("captured_face")
    captured_face_data = st.session_state.get("captured_face_data")
    captured_embedding = st.session_state.get("captured_embedding")
    if (
        captured_face is not None
        and captured_face_data is not None
        and captured_embedding is not None
    ):
        st.divider()
        st.success("Face ready. Ab details verify karke Register Person dabao.")
        if st.button("💾 Register Person",type="primary",use_container_width=True):
            # -----------------------------------------
            # VALIDATION
            # -----------------------------------------

            if not person_id.strip():
                st.error("❌ Person ID enter karo.")
            elif not name.strip():
                st.error("❌ Name enter karo.")
            elif person_exists(person_id.strip()):
                st.error("❌ This Person ID already exists.")
            else:
                # -------------------------------------
                # SAVE TO DATABASE
                # -------------------------------------

                embedding_bytes = (
                    embedding_to_bytes(
                        captured_embedding
                    )
                )
                add_person(
                    person_id.strip(),
                    name.strip(),
                    department.strip(),
                    embedding_bytes
                )
                st.success(f"🎉 {name} successfully registered!")
                st.balloons()

                # -------------------------------------
                # CLEAR SESSION
                # -------------------------------------

                st.session_state["captured_face"] = None
                st.session_state["captured_face_data"] = None
                st.session_state["captured_embedding"] = None

# =====================================================
# LIVE ATTENDANCE
# =====================================================

elif menu == "📸 Live Attendance":
    st.title("📸 Live Automatic Attendance")
    people = get_people()
    if not people:
        st.warning("⚠️ No registered people.")
        st.info("First register a person.")
    else:
        st.success(f"🟢 {len(people)} registered people available.")
        st.write(
            "Start the camera and look at it. "
            "Recognition + attendance will happen automatically."
        )
        webrtc_streamer(
            key="attendance",
            mode=WebRtcMode.SENDRECV,
            media_stream_constraints={
                "video": True,
                "audio": False
            },
            video_processor_factory=lambda:
                AttendanceProcessor(
                    detector,
                    recognizer
                ),
            async_processing=True
        )


# =====================================================
# ATTENDANCE RECORDS
# =====================================================

elif menu == "📋 Attendance Records":
    st.title("📋 Attendance Records")
    attendance = get_attendance()
    if attendance:
        df = pd.DataFrame(
            attendance,
            columns=[
                "Person ID",
                "Name",
                "Date",
                "Time",
                "Status"
            ]
        )
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )
        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Attendance CSV",
            csv,
            "attendance.csv",
            "text/csv"
        )
    else:
        st.info("No attendance records found.")


# =====================================================
# REGISTERED PEOPLE
# =====================================================

elif menu == "👥 Registered People":
    st.title("👥 Registered People")
    people = get_people()
    if people:
        data = []
        for row in people:
            data.append([
                row[1],
                row[2],
                row[3],
                row[5]
            ])
        df = pd.DataFrame(
            data,
            columns=[
                "Person ID",
                "Name",
                "Department",
                "Registered At"
            ]
        )
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No people registered.")