# Filename: disaster_relief_app.py

import streamlit as st
import os, cv2, numpy as np, pandas as pd
from datetime import datetime
from twilio.rest import Client
import matplotlib.pyplot as plt
import base64


# ✅ SAFELY INITIALIZE SESSION STATE BEFORE ANYTHING ELSE
if "page" not in st.session_state:
    st.session_state["page"] = "home"
if "admin_logged_in" not in st.session_state:
    st.session_state["admin_logged_in"] = False
if "face_verified" not in st.session_state:
    st.session_state["face_verified"] = False

for key in ["new_id", "new_name", "new_phone", "registered"]:
    if key not in st.session_state:
        st.session_state[key] = ""

# === Constants & Paths ===
ADMIN_FACE_DIR = "admin_faces"
BENEFICIARY_FACE_DIR = "faces_db"
ADMIN_DB_FILE = "admins.csv"
AADHAAR_DB_FILE = "aadhaar_data.csv"
ALLOCATION_LOG = "allocation_log.csv"
USER_FEEDBACK_FILE = "user_feedback.csv"
ADMIN_MODEL_FILE = "admin_model.yml"
ADMIN_LABEL_MAP_FILE = "admin_label_map.npy"
BEN_MODEL_FILE = "ben_model.yml"
BEN_LABEL_MAP_FILE = "ben_label_map.npy"
ADMIN_SCAM_PASS = "admin@1074"

TWILIO_SID = 'ACae72850c44cf6e71ef98573e0ed16277'
TWILIO_AUTH_TOKEN = 'e4ee964e98ce985a5b2f260fa8887b20'
TWILIO_FROM = '+16318574659'
ADMIN_PHONE = '+917820940517'

os.makedirs(ADMIN_FACE_DIR, exist_ok=True)
os.makedirs(BENEFICIARY_FACE_DIR, exist_ok=True)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def set_background(image_path):
    if not os.path.exists(image_path):
        return
    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode()
    bg_style = f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpeg;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }}
    </style>
    """
    st.markdown(bg_style, unsafe_allow_html=True)


def send_sms(to, msg):
    try:
        Client(TWILIO_SID, TWILIO_AUTH_TOKEN).messages.create(body=msg, from_=TWILIO_FROM, to=to)
    except Exception as e:
        st.error(f"SMS Error: {e}")


def capture_face_and_save(folder, label):
    path = os.path.join(folder, f"{label}.jpg")
    cap = cv2.VideoCapture(0)
    st.info("Capturing face. Please position your face in front of the camera.")
    captured = False
    while not captured:
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            cv2.imwrite(path, face_img)
            captured = True
            break
    cap.release()
    return path if captured else None


def train_face_model(image_dir, model_path, label_map_path):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, labels, label_map = [], [], {}
    for i, filename in enumerate(os.listdir(image_dir)):
        if filename.endswith(".jpg"):
            img = cv2.imread(os.path.join(image_dir, filename), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                labels.append(i)
                label_map[i] = os.path.splitext(filename)[0]
    if faces:
        recognizer.train(faces, np.array(labels))
        recognizer.save(model_path)
        np.save(label_map_path, label_map)


def recognize_face(model_file, label_map_file, expected_label):
    if not os.path.exists(model_file) or not os.path.exists(label_map_file):
        return False, "Model or label map missing."
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(model_file)
    label_map = np.load(label_map_file, allow_pickle=True).item()
    cap = cv2.VideoCapture(0)
    verified = False
    st.info("Look at the camera to verify.")
    frame_count = 0
    MAX_FRAMES = 100
    while frame_count < MAX_FRAMES:
        frame_count += 1
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            label, confidence = recognizer.predict(face_img)
            predicted = label_map.get(label, "")
            if predicted == expected_label and confidence < 60:
                verified = True
                break
        if verified:
            break
    cap.release()
    return (True, "Face verified") if verified else (False, "Face verification failed.")


def load_df(file, columns=None, index=None):
    if os.path.exists(file):
        df = pd.read_csv(file, dtype=str)
        if index and index in df.columns:
            df.set_index(index, inplace=True)
        return df
    return pd.DataFrame(columns=columns or [])

# === SAFELY INITIALIZE SESSION STATE FIRST ===
for key, default in {
    "page": "home",
    "admin_logged_in": False,
    "face_verified": False
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

st.set_page_config(layout="centered", page_title="Aadhaar Relief System")

# === Home Screen with Background and Title ===
if st.session_state["page"] == "home":
    set_background("assets/home_bg.jpg")  # ✅ Add your background image here

    st.markdown("""
        <h1 style='text-align:center; color:white; text-shadow: 2px 2px 4px #000000;'>
            Aadhaar-Based Disaster Relief Management System
        </h1>
        <h4 style='text-align:center; color:white;'>
            Select Role
        </h4>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🙋 User Login", use_container_width=True):
            st.session_state["page"] = "user"
        st.write("")
        if st.button("🚚 Distributor Login", use_container_width=True):
            st.session_state["page"] = "distributor"
        st.write("")
        if st.button("🛡️ Admin Login", use_container_width=True):
            st.session_state["page"] = "admin"
    st.stop()



# === Set Background Based on Selection ===
if st.session_state["page"] == "admin":
    set_background("assets/admin_bg.jpg")
    menu = "Admin Login"
elif st.session_state["page"] == "distributor":
    set_background("assets/distributor_bg.jpg")
    menu = "Distributor Login"
elif st.session_state["page"] == "user":
    set_background("assets/user_bg.jpg")
    menu = "User Login"
else:
    menu = None

# === Back Button ===
if st.button("🔙 Back to Home"):
    st.session_state["page"] = "home"
    st.rerun()

st.title("Aadhaar-Based Disaster Relief System")

# Continue with logic for each menu selection...
# Use `if menu == "Distributor Login":`, `elif menu == "Admin Login":`, etc.
# to define the login pages and dashboards accordingly.

# === Distributor Login ===
if menu == "Distributor Login":
    st.subheader("🧑‍💻Distributor Login")
    username = st.text_input("👤Username")
    password = st.text_input("🗝️Password", type="password")

    if st.button("🔓Login"):
        admins = load_df(ADMIN_DB_FILE)
        match = admins[(admins.username == username) & (admins.password == password)]
        if match.empty:
            st.error("Incorrect username or password.")
        else:
            train_face_model(ADMIN_FACE_DIR, ADMIN_MODEL_FILE, ADMIN_LABEL_MAP_FILE)
            success, msg = recognize_face(ADMIN_MODEL_FILE, ADMIN_LABEL_MAP_FILE, username)
            if success:
                st.success(f"{msg}")
                st.session_state.admin_logged_in = True
                st.session_state.admin_user = username
            else:
                st.error(f"{msg}")

if st.session_state.get("admin_logged_in") and menu == "Distributor Login":
    st.success(f"Welcome {st.session_state.admin_user}")
    if st.button("🔚Logout"):
        st.session_state.admin_logged_in = False
        st.session_state.admin_user = None
        st.session_state.face_verified = False
        st.success("Logged out successfully.")
        st.rerun()

    tab = st.selectbox("Distributor Dashboard", ["📦Resource Allocation", "📋Summary"])
    aadhaar_db = load_df(AADHAAR_DB_FILE, index="aadhaar_id")
    alloc_log = load_df(ALLOCATION_LOG, columns=["aadhaar_id", "name", "resources", "timestamp"])
    user_fb = load_df(USER_FEEDBACK_FILE)

    if tab == "📦Resource Allocation":
        aid = st.text_input("🪪Aadhaar ID")

        water = st.checkbox("Water")
        food = st.checkbox("Food")
        first_aid = st.checkbox("First Aid")

        resources_selected = []
        if water: resources_selected.append("Water")
        if food: resources_selected.append("Food")
        if first_aid: resources_selected.append("First Aid")

        if st.button("🔎Validate ID"):
            if aid in aadhaar_db.index:
                st.success(f"Valid ID. Name: {aadhaar_db.loc[aid, 'name']}")
            else:
                st.error("Invalid Aadhaar ID")

        if st.button("🧑‍🦰Verify Face"):
            train_face_model(BENEFICIARY_FACE_DIR, BEN_MODEL_FILE, BEN_LABEL_MAP_FILE)
            success, msg = recognize_face(BEN_MODEL_FILE, BEN_LABEL_MAP_FILE, aid)
            st.session_state.face_verified = success
            if success:
                st.success(f"{msg}")
            else:
                st.error(f"{msg}")

        if st.button("📦Allocate"):
            if aid not in aadhaar_db.index:
                st.error("Invalid Aadhaar ID")
            elif not resources_selected:
                st.error("Please select at least one resource.")
            elif not st.session_state.get("face_verified"):
                st.error("Face not verified")
            elif not alloc_log[alloc_log.aadhaar_id == aid].empty:
                send_sms(ADMIN_PHONE, f"Duplicate allocation attempt: {aid}")
                st.warning("Already allocated.")
            else:
                row = {
                    "aadhaar_id": aid,
                    "name": aadhaar_db.loc[aid, "name"],
                    "resources": ", ".join(resources_selected),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                alloc_log = pd.concat([alloc_log, pd.DataFrame([row])], ignore_index=True)
                alloc_log.to_csv(ALLOCATION_LOG, index=False)
                st.success("Resources allocated")

    elif tab == "📋Summary":
        if alloc_log.empty:
            st.info("No allocations yet.")
        else:
            st.dataframe(alloc_log)
            st.download_button("Download Allocation Log", alloc_log.to_csv(index=False), "allocation_log.csv")
            if st.button("Send Summary SMS"):
                msg = "\n".join(f"{row.aadhaar_id}: {row.resources}" for _, row in alloc_log.iterrows())
                send_sms(ADMIN_PHONE, msg)
                st.success("Summary SMS sent.")

# === Admin Login ===
elif menu == "Admin Login":
    st.subheader("🕵️‍♂️Admin Login")
    pw = st.text_input("🗝️Enter Admin Password", type="password")
    if st.button("🔓Login"):
        if pw != ADMIN_SCAM_PASS:
            st.error("Access Denied")
        else:
            alloc_log = load_df(ALLOCATION_LOG)
            user_fb = load_df(USER_FEEDBACK_FILE)
            aadhaar_db = load_df(AADHAAR_DB_FILE)

            tab1, tab2, tab3 = st.tabs([
                "📋 Allocation Log", "🕵️ Scam Detection", "📊 Feedback Analysis"
            ])

            with tab1:
                st.markdown("### 📋 Resource Allocation Log")
                if alloc_log.empty:
                    st.warning("No allocations found.")
                else:
                    st.dataframe(alloc_log)
                    total_users = len(aadhaar_db)
                    allocated_users = alloc_log["aadhaar_id"].nunique()
                    remaining_users = total_users - allocated_users
                    
                    # === Resource Statistics ===
                    total_resource_capacity = 100  # 🔧 Set your total stock here
                    total_distributed_count = len(alloc_log)  # 1 resource per user
                    remaining_resource_count = total_resource_capacity - total_distributed_count

                    st.markdown(f"""
                        #### 🔎 User Overview:
                        - 👥 **Total Users Registered**: `{total_users}`
                        - ✅ **Users Allocated Resources**: `{allocated_users}`
                        - ❗ **Remaining Users (No Allocation)**: `{remaining_users}`
                        
                        #### 📦 Resource Overview:
                        - 📦 **Total Available Resources**: `{total_resource_capacity}`
                        - 🚚 **Resources Distributed (1 per user)**: `{total_distributed_count}`
                        - 📉 **Remaining Resources**: `{remaining_resource_count}`
                    """)
                    st.download_button("Download Allocation Log", alloc_log.to_csv(index=False), "allocation_log.csv")

            with tab2:
                st.markdown("### 🕵️ Scam Detection Results")
                if alloc_log.empty:
                    st.warning("No allocation logs found.")
                elif user_fb.empty:
                    st.warning("No user feedback available.")
                else:
                    merged = pd.merge(alloc_log, user_fb, on="aadhaar_id", how="left", suffixes=('', '_fb'))
                    scam_keywords = ["water, food, first aid", "helpful", "received"]
                    results, counts = [], {"Clean": 0, "Suspicious": 0, "No Feedback": 0}

                    for _, row in merged.iterrows():
                        fb = str(row.get("feedback") or "").strip().lower()
                        name = row.get("name", "Unknown")
                        aid = row["aadhaar_id"]
                        res = row.get("resources", "N/A")
                        ts = row.get("timestamp", "N/A")
                        label = f"{name} ({aid})"
                        if not fb or fb == "nan":
                            status = "No Feedback"
                            msg = "⚠️ No feedback"
                        elif any(kw in fb for kw in scam_keywords):
                            status = "Clean"
                            msg = "✅ Clean"
                        else:
                            status = "Suspicious"
                            msg = "🚨 Suspicious"
                        counts[status] += 1
                        st.markdown(f"**{msg}** | 👤 {label} | 💬 Feedback: `{fb}` | 📦 Resources: `{res}` | 🕒 Time: `{ts}`")
                        results.append({
                            "aadhaar_id": aid,
                            "name": name,
                            "resources": res,
                            "timestamp": ts,
                            "feedback": fb,
                            "status": status
                        })

                    st.markdown("### 🔢 Scam Detection Summary")
                    st.info(f"✅ Clean: {counts['Clean']} | 🚨 Suspicious: {counts['Suspicious']} | ⚠️ No Feedback: {counts['No Feedback']}")
                    scam_df = pd.DataFrame(results)
                    scam_df.loc[len(scam_df.index)] = {
                        "aadhaar_id": "TOTAL",
                        "name": "",
                        "resources": "",
                        "timestamp": "",
                        "feedback": "",
                        "status": f"Clean: {counts['Clean']}, Suspicious: {counts['Suspicious']}, No Feedback: {counts['No Feedback']}"
                    }
                    st.download_button("Download Scam Detection Summary", scam_df.to_csv(index=False), "scam_detection_summary.csv")

            with tab3:
                st.markdown("### 📊 Feedback Analysis Pie Chart")
                pos = user_fb["feedback"].astype(str).str.contains(
                    "water, food, first aid|helpful|received", case=False, na=False
                ).sum()
                neg = len(user_fb) - pos
                fig, ax = plt.subplots()
                ax.pie([pos, neg], labels=["Positive", "Negative"], autopct="%1.1f%%", colors=["green", "red"])
                st.pyplot(fig)
                
        
# === User Login ===
elif menu == "User Login":
    st.subheader("👷‍♂️User Login")

    aid = st.text_input("🪪Enter Aadhaar ID")

    aadhaar_db = load_df(AADHAAR_DB_FILE, index="aadhaar_id")
    user_fb = load_df(USER_FEEDBACK_FILE)

    if st.button("🧑‍🦰Verify Face"):
        if aid not in aadhaar_db.index:
            st.error("Invalid Aadhaar ID")
        elif aid in user_fb["aadhaar_id"].values:
            st.warning("You have already submitted feedback.")
        else:
            train_face_model(BENEFICIARY_FACE_DIR, BEN_MODEL_FILE, BEN_LABEL_MAP_FILE)
            success, msg = recognize_face(BEN_MODEL_FILE, BEN_LABEL_MAP_FILE, aid)
            if success:
                st.session_state["verified_user"] = aid
                st.success(f"{msg}")
                st.success(f"Welcome, {aadhaar_db.loc[aid, 'name']} 👋")
            else:
                st.error(f"{msg}")

    # Show checkboxes only after successful face verification
    if "verified_user" in st.session_state and st.session_state["verified_user"] == aid:
        st.markdown("### ✅ Select resources you received:")

        water = st.checkbox("Water")
        food = st.checkbox("Food")
        first_aid = st.checkbox("First Aid")

        if st.button("Submit Feedback"):
            selected = []
            if water: selected.append("Water")
            if food: selected.append("Food")
            if first_aid: selected.append("First Aid")

            if not selected:
                st.warning("Please select at least one resource.")
            else:
                feedback_str = ", ".join(selected)
                new_feedback = pd.DataFrame([{
                    "aadhaar_id": aid,
                    "name": aadhaar_db.loc[aid, 'name'],
                    "feedback": feedback_str,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }])
                user_fb = pd.concat([user_fb, new_feedback], ignore_index=True)
                user_fb.to_csv(USER_FEEDBACK_FILE, index=False)
                st.success("Thank you for your feedback!")
                del st.session_state["verified_user"]
                st.rerun()

