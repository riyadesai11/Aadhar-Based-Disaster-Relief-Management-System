import os
import cv2
import sys
import pandas as pd
import numpy as np
from datetime import datetime
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QLineEdit, QPushButton, QVBoxLayout, QMessageBox,
    QDialog, QTextEdit, QInputDialog, QCheckBox, QHBoxLayout
)
from PyQt5.QtCore import Qt
from twilio.rest import Client

# Constants
BENEFICIARY_FACE_DIR = "faces_db/beneficiaries"
BEN_MODEL_FILE = "beneficiary_model.yml"
BEN_LABEL_MAP_FILE = "beneficiary_labels.csv"
AADHAAR_DB_FILE = "aadhaar_data.csv"
USER_FEEDBACK_FILE = "user_feedback.csv"

# Twilio Configuration
TWILIO_SID = 'ACacbdef3f75cd1985fe160c8cd9499e5e'
TWILIO_AUTH_TOKEN = '43c7005f31b4672e12ad0f88098cd1e5'
TWILIO_PHONE_NUMBER = '+19713877492'
ADMIN_PHONE_NUMBER = '+917774957508'

# Train Face Model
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

# Recognize Face
def recognize_face(model_file, label_map_file, expected_id):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    if not os.path.exists(model_file) or not os.path.exists(label_map_file):
        return False, "Model or label file missing."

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
                return True, "Face verified successfully."
        cv2.imshow("Verifying Face", frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    return False, "Face verification failed."

# Capture Face Images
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
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        cv2.imshow("Capturing Faces (ESC to stop)", frame)
        if cv2.waitKey(1) == 27 or count >= 20:
            break

    cap.release()
    cv2.destroyAllWindows()

# Send SMS using Twilio
def send_sms_to_admin(message):
    try:
        client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)
        client.messages.create(
            body=message,
            from_=TWILIO_PHONE_NUMBER,
            to=ADMIN_PHONE_NUMBER
        )
    except Exception as e:
        print("Failed to send SMS:", e)

# Feedback Window
class FeedbackWindow(QDialog):
    def __init__(self, aadhaar_id, name):
        super().__init__()
        self.setWindowTitle("User Feedback")
        self.setGeometry(600, 300, 400, 400)
        self.aadhaar_id = aadhaar_id
        self.name = name

        layout = QVBoxLayout()
        layout.addWidget(QLabel(f"Welcome {name}, please provide feedback:"))


        # Received resources checkboxes
        layout.addWidget(QLabel("Select Resources Received:"))
        self.received_water = QCheckBox("Water")
        self.received_food = QCheckBox("Food")
        self.received_first_aid = QCheckBox("First Aid")
        layout.addWidget(self.received_water)
        layout.addWidget(self.received_food)
        layout.addWidget(self.received_first_aid)

        # Needed resources checkboxes
        layout.addWidget(QLabel("Select Resources Needed:"))
        self.need_water = QCheckBox("Water")
        self.need_food = QCheckBox("Food")
        self.need_first_aid = QCheckBox("First Aid")
        layout.addWidget(self.need_water)
        layout.addWidget(self.need_food)
        layout.addWidget(self.need_first_aid)

        submit_btn = QPushButton("Submit Feedback")
        submit_btn.clicked.connect(self.submit_feedback)
        layout.addWidget(submit_btn)

        self.setLayout(layout)

    def submit_feedback(self):
        if os.path.exists(USER_FEEDBACK_FILE):
            existing = pd.read_csv(USER_FEEDBACK_FILE, dtype=str)
            if self.aadhaar_id in existing["aadhaar_id"].values:
                QMessageBox.warning(self, "Already Submitted", "You have already submitted feedback.")
                return

        # Compose needed resources string from NEED checkboxes
        needed_items = []
        if self.need_water.isChecked():
            needed_items.append("Water")
        if self.need_food.isChecked():
            needed_items.append("Food")
        if self.need_first_aid.isChecked():
            needed_items.append("First Aid")
        needed_str = ", ".join(needed_items) if needed_items else ""
        
        # Compose received feedback string from RECEIVED checkboxes
        received_items = []
        if self.received_water.isChecked():
            received_items.append("Water")
        if self.received_food.isChecked():
            received_items.append("Food")
        if self.received_first_aid.isChecked():
            received_items.append("First Aid")
        feedback_str = ", ".join(received_items) if received_items else ""


        feedback_data = {
            "aadhaar_id": self.aadhaar_id,
            "name": self.name,
            "feedback": feedback_str,
            "resources_needed": needed_str,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        feedback_df = pd.DataFrame([feedback_data])

        if os.path.exists(USER_FEEDBACK_FILE):
            existing = pd.read_csv(USER_FEEDBACK_FILE, dtype=str)
            feedback_df = pd.concat([existing, feedback_df], ignore_index=True)

        feedback_df.to_csv(USER_FEEDBACK_FILE, index=False)

        # Send SMS with both needs and received info for admin awareness
        message = f"{self.name} (Aadhaar: {self.aadhaar_id}) feedback:\nReceived: {feedback_str if feedback_str else 'None'}\nNeeds: {needed_str if needed_str else 'None'}"
        send_sms_to_admin(message)

        QMessageBox.information(self, "Thank You", "Your feedback has been submitted.")
        self.accept()

# Login and Registration Window
class FeedbackLoginApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("User Feedback System")
        self.setGeometry(500, 200, 400, 250)

        layout = QVBoxLayout()
        login_btn = QPushButton("User Feedback Login")
        login_btn.clicked.connect(self.user_login)
        layout.addWidget(login_btn)

        register_btn = QPushButton("User Face Registration")
        register_btn.clicked.connect(self.user_register)
        layout.addWidget(register_btn)

        self.setLayout(layout)

    def user_login(self):
        aadhaar_id, ok = QInputDialog.getText(self, "User Login", "Enter Aadhaar ID:")
        if not ok or not aadhaar_id:
            return

        if not os.path.exists(AADHAAR_DB_FILE):
            QMessageBox.critical(self, "Error", "Aadhaar DB not found.")
            return

        aadhaar_df = pd.read_csv(AADHAAR_DB_FILE, dtype=str)
        person = aadhaar_df[aadhaar_df["aadhaar_id"] == aadhaar_id]
        if person.empty:
            QMessageBox.warning(self, "Not Found", "Aadhaar ID not found.")
            return

        name = person.iloc[0]["name"]

        # Face recognition check
        verified, msg = recognize_face(BEN_MODEL_FILE, BEN_LABEL_MAP_FILE, aadhaar_id)
        if not verified:
            QMessageBox.warning(self, "Face Verification Failed", msg)
            return

        # Open feedback window
        feedback_win = FeedbackWindow(aadhaar_id, name)
        feedback_win.exec_()

    def user_register(self):
        aadhaar_id, ok = QInputDialog.getText(self, "User Registration", "Enter Aadhaar ID for face registration:")
        if not ok or not aadhaar_id:
            return

        if not os.path.exists(AADHAAR_DB_FILE):
            QMessageBox.critical(self, "Error", "Aadhaar DB not found.")
            return

        aadhaar_df = pd.read_csv(AADHAAR_DB_FILE, dtype=str)
        person = aadhaar_df[aadhaar_df["aadhaar_id"] == aadhaar_id]
        if person.empty:
            QMessageBox.warning(self, "Not Found", "Aadhaar ID not found.")
            return

        capture_faces(aadhaar_id, BENEFICIARY_FACE_DIR)
        train_face_model(BENEFICIARY_FACE_DIR, BEN_MODEL_FILE, BEN_LABEL_MAP_FILE)
        QMessageBox.information(self, "Success", "Face registration completed.")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = FeedbackLoginApp()
    win.show()
    sys.exit(app.exec_())
