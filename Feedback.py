import streamlit as st
import pandas as pd
import os
import cv2
import base64

# === Constants ===
ADMIN_FACE_DIR = "admin_faces"
BENEFICIARY_FACE_DIR = "faces_db"
ADMIN_DB_FILE = "admins.csv"
AADHAAR_DB_FILE = "aadhaar_data.csv"
SUPER_ADMIN_PASSWORD = "admin123"  # Change this as needed

# === Set Background Image ===
def set_background(image_file):
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: url("data:image/jpg;base64,{image_file}");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

def load_image_base64(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode()

# === Call background function ===
bg_image = load_image_base64("assets/home_bg.jpg")  # or .png
set_background(bg_image)


# === Ensure directories exist ===
os.makedirs(ADMIN_FACE_DIR, exist_ok=True)
os.makedirs(BENEFICIARY_FACE_DIR, exist_ok=True)

# === Initialize session state ===
for key in [
    "auth", "beneficiary_success", "beneficiary_face_captured",
    "admin_success", "admin_face_captured"
]:
    if key not in st.session_state:
        st.session_state[key] = False

# === Title ===
st.title("🔐 New Registration Panel     [Government Authority]")

# === Logout Button ===
if st.session_state["auth"]:
    if st.button("🔒 Logout"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
else:
    pw = st.text_input("Enter Registration Panel Password", type="password")
    if st.button("🔓 Login"):
        if pw == SUPER_ADMIN_PASSWORD:
            st.session_state["auth"] = True
            st.success("✅ Access granted.")
        else:
            st.error("❌ Incorrect password.")
    st.stop()

# === Tab Layout ===
tab1, tab2 = st.tabs(["🧍 Beneficiary Registration", "🧑‍💼 Distributor Registration"])

# === Beneficiary Registration ===
with tab1:
    st.subheader("Register Beneficiary")

    bid = st.text_input("🪪 Aadhaar ID", key="reg_bid")
    bname = st.text_input("👤 Full Name", key="reg_bname")
    bphone = st.text_input("📞 Phone Number", key="reg_bphone")

    if os.path.exists(AADHAAR_DB_FILE):
        bdb = pd.read_csv(AADHAAR_DB_FILE, dtype=str)
    else:
        bdb = pd.DataFrame(columns=["aadhaar_id", "name", "phone"])

    if st.button("📸 Capture Beneficiary Face"):
        if not bid or not bname or not bphone:
            st.warning("Fill all fields before capturing face.")
        elif bid in bdb["aadhaar_id"].values:
            st.warning("This Aadhaar ID is already registered.")
        else:
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            cap = cv2.VideoCapture(0)
            st.info("📷 Capturing face. Please look at the camera...")
            captured = False
            while not captured:
                ret, frame = cap.read()
                if not ret:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                for (x, y, w, h) in faces:
                    face_img = gray[y:y+h, x:x+w]
                    cv2.imwrite(os.path.join(BENEFICIARY_FACE_DIR, f"{bid}.jpg"), face_img)
                    captured = True
                    break
            cap.release()
            cv2.destroyAllWindows()
            if captured:
                st.success("✅ Face captured.")
                st.session_state["beneficiary_face_captured"] = True
            else:
                st.error("❌ Face not detected.")

    if st.button("✅ Register Beneficiary"):
        if not bid or not bname or not bphone:
            st.warning("All fields required.")
        elif bid in bdb["aadhaar_id"].values:
            st.warning("Aadhaar already registered.")
        elif not st.session_state["beneficiary_face_captured"]:
            st.warning("Capture face before registering.")
        else:
            bdb = pd.concat([bdb, pd.DataFrame([{
                "aadhaar_id": bid,
                "name": bname,
                "phone": bphone
            }])], ignore_index=True)
            bdb.to_csv(AADHAAR_DB_FILE, index=False)
            st.session_state["beneficiary_success"] = True
            st.session_state["beneficiary_face_captured"] = False
            st.rerun()

    if st.session_state["beneficiary_success"]:
        st.success("🎉 Beneficiary registered successfully!")
        st.session_state["beneficiary_success"] = False

# === Admin Registration ===
with tab2:
    st.subheader("Register Distributor")

    admin_username = st.text_input("👤 Username", key="admin_username")
    admin_password = st.text_input("🔑 Password", type="password", key="admin_password")
    admin_phone = st.text_input("📞 Phone Number", key="admin_phone")

    if os.path.exists(ADMIN_DB_FILE):
        admindb = pd.read_csv(ADMIN_DB_FILE, dtype=str)
    else:
        admindb = pd.DataFrame(columns=["username", "password", "phone"])

    if st.button("📸 Capture Admin Face"):
        if not admin_username or not admin_password or not admin_phone:
            st.warning("Fill all fields before capturing face.")
        elif admin_username in admindb["username"].values:
            st.warning("This username is already registered.")
        else:
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            cap = cv2.VideoCapture(0)
            st.info("📷 Capturing face. Please look at the camera...")
            captured = False
            while not captured:
                ret, frame = cap.read()
                if not ret:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                for (x, y, w, h) in faces:
                    face_img = gray[y:y+h, x:x+w]
                    cv2.imwrite(os.path.join(ADMIN_FACE_DIR, f"{admin_username}.jpg"), face_img)
                    captured = True
                    break
            cap.release()
            cv2.destroyAllWindows()
            if captured:
                st.success("✅ Face captured.")
                st.session_state["admin_face_captured"] = True
            else:
                st.error("❌ Face not detected.")

    if st.button("✅ Register Distributor"):
        if not admin_username or not admin_password or not admin_phone:
            st.warning("All fields required.")
        elif admin_username in admindb["username"].values:
            st.warning("Username already exists.")
        elif not st.session_state["admin_face_captured"]:
            st.warning("Capture face before registering.")
        else:
            admindb = pd.concat([admindb, pd.DataFrame([{
                "username": admin_username,
                "password": admin_password,
                "phone": admin_phone
            }])], ignore_index=True)
            admindb.to_csv(ADMIN_DB_FILE, index=False)
            st.session_state["admin_success"] = True
            st.session_state["admin_face_captured"] = False
            st.rerun()

    if st.session_state["admin_success"]:
        st.success("🎉 Distributor registered successfully!")
        st.session_state["admin_success"] = False
