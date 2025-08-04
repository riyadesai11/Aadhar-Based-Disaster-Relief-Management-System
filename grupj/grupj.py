# Filename: disaster_relief_system.py

import sys, os, cv2, numpy as np, pandas as pd
from datetime import datetime
from PyQt5.QtWidgets import *
from PyQt5.QtCore import Qt
from twilio.rest import Client

# === Constants & Paths ===
ADMIN_FACE_DIR = "admin_faces"
BENEFICIARY_FACE_DIR = "faces_db"
ADMIN_DB_FILE = "admins.csv"
AADHAAR_DB_FILE = "aadhaar_data.csv"
ALLOCATION_LOG = "allocation_log.csv"
ADMIN_MODEL_FILE = "admin_model.yml"
ADMIN_LABEL_MAP_FILE = "admin_label_map.npy"
BEN_MODEL_FILE = "ben_model.yml"
BEN_LABEL_MAP_FILE = "ben_label_map.npy"

# Twilio SMS Settings
TWILIO_SID = 'ACacbdef3f75cd1985fe160c8cd9499e5e'
TWILIO_AUTH_TOKEN = '43c7005f31b4672e12ad0f88098cd1e5'
TWILIO_FROM = '+19713877492'
ADMIN_PHONE = '+917774957508'

# Init dirs
os.makedirs(ADMIN_FACE_DIR, exist_ok=True)
os.makedirs(BENEFICIARY_FACE_DIR, exist_ok=True)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# === Helper Functions ===

def send_sms(to, msg):
    try:
        Client(TWILIO_SID, TWILIO_AUTH_TOKEN).messages.create(body=msg, from_=TWILIO_FROM, to=to)
    except Exception as e:
        print("SMS Error:", e)

def capture_face_and_save(folder, label):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{label}.jpg")
    cap = cv2.VideoCapture(0)
    captured = False
    while not captured:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.imshow("Press 'C' to capture", frame)
            if cv2.waitKey(1) & 0xFF == ord("c"):
                cv2.imwrite(path, face_img)
                captured = True
                break
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    return path

def train_face_model(image_dir, model_path, label_map_path):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, labels, label_map = [], [], {}
    for i, filename in enumerate(os.listdir(image_dir)):
        if filename.endswith(".jpg"):
            img = cv2.imread(os.path.join(image_dir, filename), cv2.IMREAD_GRAYSCALE)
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
    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            label, confidence = recognizer.predict(face_img)
            predicted = label_map.get(label, "")
            if predicted == expected_label and confidence < 60:
                verified = True
                cap.release()
                cv2.destroyAllWindows()
                return True, "Face verified."
            else:
                cv2.putText(frame, "Mismatch", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("Face Verification", frame)
        if cv2.waitKey(1) & 0xFF == ord("e"):
            break
    cap.release()
    cv2.destroyAllWindows()
    return False, "Face verification failed."

# === Admin Login Dialog ===
class AdminLogin(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Admin Login")
        self.setGeometry(500, 300, 300, 180)
        layout = QVBoxLayout()

        self.username_input = QLineEdit()
        self.password_input = QLineEdit()
        self.password_input.setEchoMode(QLineEdit.Password)

        layout.addWidget(QLabel("Username:"))
        layout.addWidget(self.username_input)
        layout.addWidget(QLabel("Password:"))
        layout.addWidget(self.password_input)

        login_btn = QPushButton("Login")
        login_btn.clicked.connect(self.check_login)
        layout.addWidget(login_btn)

        reg_btn = QPushButton("Register Admin")
        reg_btn.clicked.connect(self.register)
        layout.addWidget(reg_btn)

        self.setLayout(layout)

    def check_login(self):
        u = self.username_input.text().strip()
        p = self.password_input.text().strip()
        if not os.path.exists(ADMIN_DB_FILE):
            QMessageBox.critical(self, "Error", "Admin DB not found.")
            return

        df = pd.read_csv(ADMIN_DB_FILE)
        match = df[(df.username == u) & (df.password == p)]
        if match.empty:
            QMessageBox.warning(self, "Error", "Wrong username or password.")
            return

        train_face_model(ADMIN_FACE_DIR, ADMIN_MODEL_FILE, ADMIN_LABEL_MAP_FILE)
        success, msg = recognize_face(ADMIN_MODEL_FILE, ADMIN_LABEL_MAP_FILE, u)
        if success:
            self.accept()
        else:
            QMessageBox.critical(self, "Face Error", msg)

    def register(self):
        u, ok = QInputDialog.getText(self, "Register", "Enter username:")
        if not ok or not u:
            return
        p, ok = QInputDialog.getText(self, "Register", "Enter password:")
        if not ok or not p:
            return
        ph, ok = QInputDialog.getText(self, "Register", "Enter phone:")
        if not ok or not ph:
            return

        if os.path.exists(ADMIN_DB_FILE):
            df = pd.read_csv(ADMIN_DB_FILE)
        else:
            df = pd.DataFrame(columns=["username", "password", "phone"])

        if u in df['username'].values:
            QMessageBox.warning(self, "Exists", "Username already exists.")
            return

        face_path = capture_face_and_save(ADMIN_FACE_DIR, u)
        if not os.path.exists(face_path):
            QMessageBox.critical(self, "Failed", "Face not captured.")
            return

        df.loc[len(df.index)] = [u, p, ph]
        df.to_csv(ADMIN_DB_FILE, index=False)
        train_face_model(ADMIN_FACE_DIR, ADMIN_MODEL_FILE, ADMIN_LABEL_MAP_FILE)
        QMessageBox.information(self, "Registered", f"Admin {u} registered.")

# === Main Aadhaar App ===
class AadhaarApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Aadhaar-Based Disaster Relief System")
        self.setGeometry(300, 200, 500, 600)
        self.layout = QVBoxLayout()

        self.aadhaar_input = QLineEdit()
        self.verify_btn = QPushButton("Verify Face")
        self.submit_btn = QPushButton("Submit")
        self.remaining_display = QTextEdit()
        self.resource_checkboxes = [QCheckBox(r) for r in ["Food", "Water", "First Aid Kit"]]

        self.init_ui()
        self.load_data()

    def init_ui(self):
        self.layout.addWidget(QLabel("Aadhaar ID:"))
        self.layout.addWidget(self.aadhaar_input)

        validate_btn = QPushButton("Validate Aadhaar")
        validate_btn.clicked.connect(self.validate_aadhaar)
        self.layout.addWidget(validate_btn)

        self.verify_btn.clicked.connect(self.verify_face)
        self.verify_btn.setEnabled(False)
        self.layout.addWidget(self.verify_btn)

        for cb in self.resource_checkboxes:
            cb.setEnabled(False)
            self.layout.addWidget(cb)

        self.submit_btn.clicked.connect(self.submit_allocation)
        self.submit_btn.setEnabled(False)
        self.layout.addWidget(self.submit_btn)

        export_btn = QPushButton("Export Summary")
        export_btn.clicked.connect(self.export_summary)
        self.layout.addWidget(export_btn)

        send_btn = QPushButton("Send Summary to Admin")
        send_btn.clicked.connect(self.send_summary)
        self.layout.addWidget(send_btn)

        self.remaining_display.setReadOnly(True)
        self.layout.addWidget(QLabel("Remaining Aadhaar IDs:"))
        self.layout.addWidget(self.remaining_display)

        self.setLayout(self.layout)

    def load_data(self):
        self.aadhaar_db = {}
        if os.path.exists(AADHAAR_DB_FILE):
            df = pd.read_csv(AADHAAR_DB_FILE, dtype=str)
            self.aadhaar_db = {row["aadhaar_id"]: row for _, row in df.iterrows()}
        if os.path.exists(ALLOCATION_LOG):
            self.allocation_log = pd.read_csv(ALLOCATION_LOG, dtype=str)
        else:
            self.allocation_log = pd.DataFrame(columns=["aadhaar_id", "name", "resources", "timestamp"])
        self.update_remaining()

    def update_remaining(self):
        used = set(self.allocation_log["aadhaar_id"])
        left = [f"{k}: {v['name']}" for k, v in self.aadhaar_db.items() if k not in used]
        self.remaining_display.setText("\n".join(left))

    def validate_aadhaar(self):
        self.aadhaar_id = self.aadhaar_input.text().strip()
        if self.aadhaar_id not in self.aadhaar_db:
            QMessageBox.warning(self, "Invalid", "Aadhaar ID not found.")
            return
        if self.aadhaar_id in self.allocation_log["aadhaar_id"].values:
            send_sms(self.aadhaar_db[self.aadhaar_id]["phone"], f"Repeated attempt by {self.aadhaar_id}")
            QMessageBox.warning(self, "Duplicate", "Already allocated. Alert sent.")
            return
        self.name = self.aadhaar_db[self.aadhaar_id]["name"]
        face_file = os.path.join(BENEFICIARY_FACE_DIR, f"{self.aadhaar_id}.jpg")
        if not os.path.exists(face_file):
            capture_face_and_save(BENEFICIARY_FACE_DIR, self.aadhaar_id)
        train_face_model(BENEFICIARY_FACE_DIR, BEN_MODEL_FILE, BEN_LABEL_MAP_FILE)
        self.verify_btn.setEnabled(True)

    def verify_face(self):
        success, msg = recognize_face(BEN_MODEL_FILE, BEN_LABEL_MAP_FILE, self.aadhaar_id)
        if success:
            for cb in self.resource_checkboxes:
                cb.setEnabled(True)
            self.submit_btn.setEnabled(True)
            QMessageBox.information(self, "Success", msg)
        else:
            QMessageBox.critical(self, "Failed", msg)

    def submit_allocation(self):
        selected = [cb.text() for cb in self.resource_checkboxes if cb.isChecked()]
        if not selected:
            QMessageBox.warning(self, "Empty", "Select at least one resource.")
            return
        self.allocation_log.loc[len(self.allocation_log.index)] = [
            self.aadhaar_id, self.name, ", ".join(selected), datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ]
        self.allocation_log.to_csv(ALLOCATION_LOG, index=False)
        QMessageBox.information(self, "Done", f"Resources allocated to {self.name}.")
        self.aadhaar_input.clear()
        for cb in self.resource_checkboxes:
            cb.setChecked(False)
            cb.setEnabled(False)
        self.verify_btn.setEnabled(False)
        self.submit_btn.setEnabled(False)
        self.update_remaining()

    def export_summary(self):
        fname, _ = QFileDialog.getSaveFileName(self, "Export CSV", "", "CSV Files (*.csv)")
        if fname:
            self.allocation_log.to_csv(fname, index=False)
            QMessageBox.information(self, "Exported", f"Saved to {fname}")

    def send_summary(self):
        msg = "\n".join([f"{row['name']} ({row['aadhaar_id']}): {row['resources']}" for _, row in self.allocation_log.iterrows()])
        if msg:
            send_sms(ADMIN_PHONE, "Relief Summary:\n" + msg[:1500])
            QMessageBox.information(self, "Sent", "Summary sent to admin.")

# === Main Entry ===
if __name__ == "__main__":
    app = QApplication(sys.argv)
    login = AdminLogin()
    if login.exec_() == QDialog.Accepted:
        window = AadhaarApp()
        window.show()
        sys.exit(app.exec_())
