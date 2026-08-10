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
    delete_person,
    delete_attendance,
    clear_all_attendance
)
from face_engine import(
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
st.sidebar.caption(f"Smart Face Recognition Attendance System — Automated,"
                    "Secure & Real-Time Attendance Management.")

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
        person_id = st.text_input("Roll No.",placeholder="Enter Your Roll No.")
        name = st.text_input("Full Name",placeholder="Enter your Name")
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
    if not attendance:
        st.info("No attendance records found.")

    else:
        # =================================================
        # SEARCH
        # =================================================

        search = st.text_input("🔎 Search Attendance",placeholder="Search by Roll No or Name...")
        search_text = search.lower().strip()
        filtered_attendance = []
        for row in attendance:
            person_id = str(row[0]).lower()

            name = str(row[1]).lower()

            if (
                search_text == ""
                or search_text in person_id
                or search_text in name
            ):
                filtered_attendance.append(row)

        st.write(
            f"Showing {len(filtered_attendance)} "
            f"of {len(attendance)} records"
        )

        # =================================================
        # TABLE
        # =================================================

        df = pd.DataFrame(
            filtered_attendance,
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

        # =================================================
        # DELETE INDIVIDUAL ATTENDANCE
        # =================================================

        st.divider()
        st.subheader("🗑️ Delete Attendance")
        if filtered_attendance:
            options = []
            for row in filtered_attendance:
                options.append(
                    f"{row[1]} | "
                    f"{row[0]} | "
                    f"{row[2]} | "
                    f"{row[3]}"
                )
            selected = st.selectbox("Select attendance record",options)
            selected_index = options.index(selected)
            selected_record = (filtered_attendance[selected_index])
            selected_person_id = (selected_record[0])
            selected_date = (selected_record[2])
            if st.button("🗑️ Delete Selected Attendance",type="secondary"):
                delete_attendance(selected_person_id,selected_date)
                st.success("Attendance deleted successfully.")
                st.rerun()

        # =================================================
        # CLEAR ALL
        # =================================================

        st.divider()
        st.subheader("⚠️ Danger Zone")
        if st.button("🗑️ Delete ALL Attendance",type="secondary"):
            st.session_state["confirm_clear_attendance"] = True

        if st.session_state.get("confirm_clear_attendance",False):
            st.error(
                "This will permanently delete "
                "ALL attendance records."
            )
            col1, col2 = st.columns(2)
            with col1:
                if st.button("⚠️ Yes, Delete Everything",type="primary"):
                    clear_all_attendance()
                    st.session_state["confirm_clear_attendance"] = False
                    st.success("All attendance deleted.")
                    st.rerun()
            with col2:
                if st.button("Cancel"):
                    st.session_state["confirm_clear_attendance"] = False
                    st.rerun()

        # =================================================
        # CSV DOWNLOAD
        # =================================================

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download CSV",
            csv,
            "attendance.csv",
            "text/csv"
        )

# =====================================================
# REGISTERED PEOPLE
# =====================================================

elif menu == "👥 Registered People":
    st.title("👥 Registered People")
    people = get_people()
    if not people:
        st.info("No registered people found.")
    else:
        # =================================================
        # SEARCH
        # =================================================

        search = st.text_input("🔎 Search Person",placeholder="Search by Roll No or Name...")

        # =================================================
        # FILTER
        # =================================================

        filtered_people = []
        for person in people:
            person_id = str(person[1]).lower()
            name = str(person[2]).lower()
            search_text = search.lower().strip()
            if (
                search_text == ""
                or search_text in person_id
                or search_text in name
            ):
                filtered_people.append(person)
        # =================================================
        # RESULT COUNT
        # =================================================

        st.write(
            f"Showing {len(filtered_people)} "
            f"of {len(people)} users"
        )

        # =================================================
        # USERS
        # =================================================

        for person in filtered_people:
            person_id = person[1]
            name = person[2]
            department = person[3]
            created_at = person[5]
            with st.container(border=True):
                col1, col2, col3, col4 = st.columns([2, 3, 2, 1])
                with col1:
                    st.write(f"**ID:** {person_id}")
                with col2:
                    st.write(f"**Name:** {name}")
                with col3:
                    st.write(
                        f"**Department:** "
                        f"{department}"
                    )
                with col4:
                    delete_key = (f"delete_user_{person_id}")
                    if st.button("🗑️ Delete",key=delete_key):
                        st.session_state["confirm_delete_user"] = person_id

                # =========================================
                # CONFIRM DELETE
                # =========================================

                if (st.session_state.get("confirm_delete_user")== person_id):
                    st.warning(
                        f"⚠️ Are you sure you want "
                        f"to delete {name} ({person_id})?"
                    )
                    st.write(
                        "This will also delete "
                        "all attendance records of this user."
                    )
                    confirm_col1, confirm_col2 = st.columns(2)
                    with confirm_col1:
                        if st.button(
                            "✅ Yes, Delete",
                            key=f"confirm_{person_id}",
                            type="primary"
                        ):
                            delete_person(person_id)
                            st.session_state["confirm_delete_user"] = None
                            st.success(f"{name} deleted successfully.")
                            st.rerun()
                    with confirm_col2:
                        if st.button("❌ Cancel",key=f"cancel_{person_id}"):
                            st.session_state["confirm_delete_user"] = None
                            st.rerun()