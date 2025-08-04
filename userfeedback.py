import os
import cv2
import pandas as pd
import numpy as np
from datetime import datetime
import streamlit as st
from twilio.rest import Client

# === Constants ===
BENEFICIARY_FACE_DIR = "faces_db/beneficiaries"
BEN_MODEL_FILE = "beneficiary_model.yml"
BEN_LABEL_MAP_FILE = "beneficiary_labels.csv"
AADHAAR_DB_FILE = "aadhaar_data.csv"
USER_FEEDBACK_FILE = "user_feedback.csv"

# Twilio Config
TWILIO_SID = 'ACacbdef3f75cd1985fe160c8cd9499e5e'
TWILIO_AUTH_TOKEN = '43c7005f31b4672e12ad0f88098cd1e5'
TWILIO_PHONE_NUMBER = '+19713877492'
ADMIN_PHONE_NUMBER = '+917774957508'

# === Helper Functions ===

def send_sms_to_admin(message):
    try:
        client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)
        client.messages.create(body=message, from_=TWILIO_PHONE_NUMBER, to=ADMIN_PHONE_NUMBER)
    except Exception as e:
        st.error(f"SMS Error: {e}")

def train_face_model(face_dir, model_file, label_map_file):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, labels = [], []
    label_map = {}
    label_id = 0
    for person_id in os.listdir(face_dir):
        person_path = os.path.join(face_dir, person_id)
        if not os.path.isdir(person_path):
            continue
        label_map[label_id] = person_id
        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                labels.append(label_id)
        label_id += 1
    if faces:
        recognizer.train(faces, np.array(labels))
        recognizer.save(model_file)
        pd.DataFrame(label_map.items(), columns=["label", "id"]).to_csv(label_map_file, index=False)

def recognize_face(model_file, label_map_file, expected_id):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    if not os.path.exists(model_file) or not os.path.exists(label_map_file):
        return False, "Face model missing."
    recognizer.read(model_file)
    label_map_df = pd.read_csv(label_map_file)
    label_to_id = dict(zip(label_map_df["label"], label_map_df["id"]))
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    timeout = datetime.now().timestamp() + 10
    while datetime.now().timestamp() < timeout:
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            label, conf = recognizer.predict(face)
            predicted_id = str(label_to_id.get(label))
            if predicted_id == expected_id:
                cap.release()
                cv2.destroyAllWindows()
                return True, "Face verified"
        cv2.imshow("Verifying...", frame)
        if cv2.waitKey(1) == 27:
            break
    cap.release()
    cv2.destroyAllWindows()
    return False, "Face not matched"

def capture_faces(person_id, save_dir):
    path = os.path.join(save_dir, person_id)
    os.makedirs(path, exist_ok=True)
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            count += 1
            face_img = gray[y:y+h, x:x+w]
            cv2.imwrite(f"{path}/{count}.jpg", face_img)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.imshow("Registering Face (ESC to stop)", frame)
        if cv2.waitKey(1) == 27 or count >= 20:
            break
    cap.release()
    cv2.destroyAllWindows()

# === Streamlit UI ===

st.set_page_config("Disaster Relief Feedback", layout="centered")
st.title("🌐 Aadhaar-Based Disaster Relief Feedback System")

menu = st.sidebar.radio("Menu", ["User Login", "Register Face"])

if menu == "Register Face":
    st.header("📸 Register Face")
    aadhaar_id = st.text_input("Enter Aadhaar ID")
    if st.button("Capture Face"):
        if not aadhaar_id:
            st.warning("Enter Aadhaar ID.")
        elif not os.path.exists(AADHAAR_DB_FILE):
            st.error("Aadhaar DB not found.")
        else:
            df = pd.read_csv(AADHAAR_DB_FILE, dtype=str)
            if aadhaar_id not in df["aadhaar_id"].values:
                st.error("Aadhaar ID not found.")
            else:
                capture_faces(aadhaar_id, BENEFICIARY_FACE_DIR)
                train_face_model(BENEFICIARY_FACE_DIR, BEN_MODEL_FILE, BEN_LABEL_MAP_FILE)
                st.success("Face registered and model trained.")

elif menu == "User Login":
    st.header("👤 User Feedback Login")
    aadhaar_id = st.text_input("Enter Aadhaar ID")

    if aadhaar_id:
        verified = False
        name = ""
        feedback_exists = False
        if os.path.exists(USER_FEEDBACK_FILE):
            existing = pd.read_csv(USER_FEEDBACK_FILE, dtype=str)
            feedback_exists = aadhaar_id in existing["aadhaar_id"].values
        if not feedback_exists:
            if st.button("Verify Face and Proceed"):
                df = pd.read_csv(AADHAAR_DB_FILE, dtype=str)
                user = df[df["aadhaar_id"] == aadhaar_id]
                if user.empty:
                    st.error("Invalid Aadhaar ID.")
                else:
                    name = user.iloc[0]["name"]
                    ok, msg = recognize_face(BEN_MODEL_FILE, BEN_LABEL_MAP_FILE, aadhaar_id)
                    if ok:
                        st.session_state["verified"] = True
                        st.session_state["aadhaar_id"] = aadhaar_id
                        st.session_state["name"] = name
                        st.success(f"Face Verified. Welcome, {name}!")
                    else:
                        st.error(msg)

        if st.session_state.get("verified") and st.session_state.get("aadhaar_id") == aadhaar_id:
            st.subheader("Resources Received")
            received = []
            if st.checkbox("Water", key="r1"): received.append("Water")
            if st.checkbox("Food", key="r2"): received.append("Food")
            if st.checkbox("First Aid", key="r3"): received.append("First Aid")

            st.subheader("Resources Needed")
            needed = []
            if st.checkbox("Water", key="n1"): needed.append("Water")
            if st.checkbox("Food", key="n2"): needed.append("Food")
            if st.checkbox("First Aid", key="n3"): needed.append("First Aid")

            if st.button("Submit Feedback"):
                new = pd.DataFrame([{
                    "aadhaar_id": aadhaar_id,
                    "name": st.session_state["name"],
                    "feedback": ", ".join(received) or "None",
                    "resources_needed": ", ".join(needed) or "None",
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }])
                if os.path.exists(USER_FEEDBACK_FILE):
                    df = pd.read_csv(USER_FEEDBACK_FILE, dtype=str)
                    df = pd.concat([df, new], ignore_index=True)
                else:
                    df = new
                df.to_csv(USER_FEEDBACK_FILE, index=False)

                send_sms_to_admin(f"Feedback from {st.session_state['name']} ({aadhaar_id}): Received - {new['feedback'][0]}, Needed - {new['resources_needed'][0]}")
                st.success("✅ Feedback submitted successfully!")
                st.session_state["verified"] = False  # Reset session state

        elif feedback_exists:
            st.info("Feedback already submitted for this Aadhaar ID.")

