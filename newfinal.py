# Filename: disaster_relief_system.py

import sys, os, cv2, numpy as np, pandas as pd
from datetime import datetime
from PyQt5.QtWidgets import *
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QIcon
from twilio.rest import Client
import matplotlib.pyplot as plt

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

# Twilio SMS Settings (replace with your own credentials)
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
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.imshow("Press 'C' to capture face, 'Q' to quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("c"):
                cv2.imwrite(path, face_img)
                captured = True
                break
            elif key == ord("q"):
                cap.release()
                cv2.destroyAllWindows()
                return None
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
            if img is None:
                continue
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
                cap.release()
                cv2.destroyAllWindows()
                return True, "Face verified."
            else:
                cv2.putText(frame, "Mismatch", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("Face Verification - Press 'E' to exit", frame)
        if cv2.waitKey(1) & 0xFF == ord("e"):
            break
    cap.release()
    cv2.destroyAllWindows()
    return False, "Face verification failed."

def load_admin_db():
    if os.path.exists(ADMIN_DB_FILE):
        return pd.read_csv(ADMIN_DB_FILE, dtype=str)
    else:
        return pd.DataFrame(columns=["username", "password", "phone"])

def load_aadhaar_db():
    if os.path.exists(AADHAAR_DB_FILE):
        return pd.read_csv(AADHAAR_DB_FILE, dtype=str).set_index("aadhaar_id")
    else:
        return pd.DataFrame(columns=["aadhaar_id", "name", "phone"]).set_index("aadhaar_id")

def load_allocation_log():
    if os.path.exists(ALLOCATION_LOG):
        return pd.read_csv(ALLOCATION_LOG, dtype=str)
    else:
        return pd.DataFrame(columns=["aadhaar_id", "name", "resources", "timestamp"])

def load_user_feedback():
    if os.path.exists(USER_FEEDBACK_FILE):
        return pd.read_csv(USER_FEEDBACK_FILE, dtype=str)
    else:
        return pd.DataFrame(columns=["aadhaar_id", "name", "feedback", "timestamp"])

# === Admin Login Dialog ===
class AdminLogin(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Distributor Login")
        self.setGeometry(500, 300, 320, 210)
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

        reg_btn = QPushButton("Register Distributor")
        reg_btn.clicked.connect(self.register)
        layout.addWidget(reg_btn)

        self.setLayout(layout)

    def check_login(self):
        u = self.username_input.text().strip()
        p = self.password_input.text().strip()
        df = load_admin_db()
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

        df = load_admin_db()
        if u in df['username'].values:
            QMessageBox.warning(self, "Exists", "Username already exists.")
            return

        face_path = capture_face_and_save(ADMIN_FACE_DIR, u)
        if not face_path or not os.path.exists(face_path):
            QMessageBox.critical(self, "Failed", "Face not captured.")
            return

        df.loc[len(df.index)] = [u, p, ph]
        df.to_csv(ADMIN_DB_FILE, index=False)
        train_face_model(ADMIN_FACE_DIR, ADMIN_MODEL_FILE, ADMIN_LABEL_MAP_FILE)
        QMessageBox.information(self, "Registered", f"Admin {u} registered.")

# === Admin Dashboard Window ===
class AdminDashboard(QWidget):
    def __init__(self, admin_username):
        super().__init__()
        self.setWindowTitle(f"Distributor Dashboard - {admin_username}")
        self.setGeometry(250, 100, 900, 600)
        self.admin_username = admin_username

        self.aadhaar_db = load_aadhaar_db()
        self.allocation_log = load_allocation_log()
        self.user_feedback = load_user_feedback()

        layout = QVBoxLayout()
        tabs = QTabWidget()
        self.tabs = tabs

        # Tab 1: Resource Allocation
        tabs.addTab(self.resource_allocation_tab(), "Resource Allocation")

        # Tab 2: Allocation Summary + Export + SMS
        tabs.addTab(self.summary_tab(), "Allocation Summary")

        # Tab 3: Scam Detection
        tabs.addTab(self.scam_detection_tab(), "Scam Detection")

        # Tab 4: Feedback Analytics (Pie Chart)
        tabs.addTab(self.feedback_analytics_tab(), "Feedback Analytics")

        logout_btn = QPushButton("Logout")
        logout_btn.clicked.connect(self.logout)

        layout.addWidget(tabs)
        layout.addWidget(logout_btn)
        self.setLayout(layout)

    # === Resource Allocation Tab ===
    def resource_allocation_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()

        form_layout = QFormLayout()
        self.aadhaar_input = QLineEdit()
        self.aadhaar_input.setMaxLength(12)
        self.aadhaar_input.setPlaceholderText("Enter 12-digit Aadhaar ID")

        self.resource_input = QLineEdit()
        self.resource_input.setPlaceholderText("Enter resource details (e.g., Food, Water)")

        form_layout.addRow("Aadhaar ID:", self.aadhaar_input)
        form_layout.addRow("Resources:", self.resource_input)
        layout.addLayout(form_layout)

        btn_validate = QPushButton("Validate Aadhaar ID")
        btn_validate.clicked.connect(self.validate_aadhaar_id)
        btn_verify_face = QPushButton("Verify Beneficiary Face")
        btn_verify_face.clicked.connect(self.verify_beneficiary_face)
        btn_allocate = QPushButton("Allocate Resources")
        btn_allocate.clicked.connect(self.allocate_resources)

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(btn_validate)
        btn_layout.addWidget(btn_verify_face)
        btn_layout.addWidget(btn_allocate)
        layout.addLayout(btn_layout)

        self.status_label = QLabel("")
        layout.addWidget(self.status_label)

        tab.setLayout(layout)
        return tab

    def validate_aadhaar_id(self):
        aid = self.aadhaar_input.text().strip()
        if aid not in self.aadhaar_db.index:
            self.status_label.setText(f"<font color='red'>Invalid Aadhaar ID.</font>")
            return
        name = self.aadhaar_db.loc[aid, "name"]
        self.status_label.setText(f"<font color='green'>Valid Aadhaar ID. Name: {name}</font>")

    def verify_beneficiary_face(self):
        aid = self.aadhaar_input.text().strip()
        if aid not in self.aadhaar_db.index:
            QMessageBox.warning(self, "Error", "Invalid Aadhaar ID.")
            return
        # Train beneficiary model before recognition
        train_face_model(BENEFICIARY_FACE_DIR, BEN_MODEL_FILE, BEN_LABEL_MAP_FILE)
        success, msg = recognize_face(BEN_MODEL_FILE, BEN_LABEL_MAP_FILE, aid)
        if success:
            QMessageBox.information(self, "Face Verified", "Beneficiary face verified successfully.")
        else:
            QMessageBox.critical(self, "Face Verification Failed", msg)
    

    def is_face_registered(aadhaar_id):
        face_dir = os.path.join("faces_db", aadhaar_id)
        return os.path.exists(face_dir) and len(os.listdir(face_dir)) > 0


    def allocate_resources(self):
        aid = self.aadhaar_input.text().strip()
        resources = self.resource_input.text().strip()
        if aid not in self.aadhaar_db.index:
            QMessageBox.warning(self, "Error", "Invalid Aadhaar ID.")
            return
        if not resources:
            QMessageBox.warning(self, "Error", "Enter resource details.")
            return
        # Check if already allocated
        if not self.allocation_log[self.allocation_log.aadhaar_id == aid].empty:
            msg = f"Resources already allocated to Aadhaar ID {aid}."
            send_sms(ADMIN_PHONE, msg)
            QMessageBox.warning(self, "Duplicate Allocation", msg)
            return
        # Verify face before allocation
        train_face_model(BENEFICIARY_FACE_DIR, BEN_MODEL_FILE, BEN_LABEL_MAP_FILE)
        success, msg = recognize_face(BEN_MODEL_FILE, BEN_LABEL_MAP_FILE, aid)
        if not success:
            QMessageBox.critical(self, "Face Verification Failed", msg)
            return
        name = self.aadhaar_db.loc[aid, "name"]
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        new_row = pd.DataFrame([[aid, name, resources, now]], columns=self.allocation_log.columns)
        self.allocation_log = pd.concat([self.allocation_log, new_row], ignore_index=True)
        self.allocation_log.to_csv(ALLOCATION_LOG, index=False)
        QMessageBox.information(self, "Allocated", f"Resources allocated to {name} ({aid}) successfully.")
        self.aadhaar_input.clear()
        self.resource_input.clear()
        self.status_label.clear()

    # === Allocation Summary Tab ===
    def summary_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()

        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.load_summary()

        btn_export = QPushButton("Export Summary to CSV")
        btn_export.clicked.connect(self.export_summary)

        btn_send_sms = QPushButton("Send Summary SMS to Admin")
        btn_send_sms.clicked.connect(self.send_summary_sms)

        layout.addWidget(self.summary_text)
        layout.addWidget(btn_export)
        layout.addWidget(btn_send_sms)
        tab.setLayout(layout)
        return tab

    def load_summary(self):
        self.allocation_log = load_allocation_log()
        if self.allocation_log.empty:
            self.summary_text.setText("No allocations done yet.")
            return
        text = "Allocation Summary:\n\n"
        for i, row in self.allocation_log.iterrows():
            text += f"Aadhaar ID: {row['aadhaar_id']}\nName: {row['name']}\nResources: {row['resources']}\nAllocated At: {row['timestamp']}\n\n"
        self.summary_text.setText(text)

    def export_summary(self):
        if self.allocation_log.empty:
            QMessageBox.information(self, "Export", "No allocations to export.")
            return
        fname, _ = QFileDialog.getSaveFileName(self, "Save Summary CSV", "", "CSV Files (*.csv)")
        if fname:
            self.allocation_log.to_csv(fname, index=False)
            QMessageBox.information(self, "Exported", f"Summary exported to {fname}")

    def send_summary_sms(self):
        if self.allocation_log.empty:
            QMessageBox.information(self, "Send SMS", "No allocations to send.")
            return
        summary = "Allocation Summary:\n"
        for i, row in self.allocation_log.iterrows():
            summary += f"{row['aadhaar_id']}: {row['resources']}\n"
        send_sms(ADMIN_PHONE, summary)
        QMessageBox.information(self, "SMS Sent", "Summary sent to admin phone.")

    # === Scam Detection Tab ===
    def scam_detection_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()

        text_area = QTextEdit()
        text_area.setReadOnly(True)

        def detect():
            log = load_allocation_log()
            feedback = load_user_feedback()

            # Normalize Aadhaar ID and feedback values
            log['aadhaar_id'] = log['aadhaar_id'].astype(str).str.strip()
            feedback['aadhaar_id'] = feedback['aadhaar_id'].astype(str).str.strip()
            feedback['feedback'] = feedback['feedback'].astype(str).str.strip().str.lower()

            # Merge logs with feedback on Aadhaar ID (left join to include all allocations)
            merged = pd.merge(log, feedback, on='aadhaar_id', how='left', suffixes=('_alloc', '_fb'))

            results = ""
            for _, row in merged.iterrows():
                aadhaar = row['aadhaar_id']
                name = row['name_alloc']
                resources = row['resources']
                timestamp = row['timestamp_alloc']
                feedback_value = row.get('feedback', '')

                if pd.isna(feedback_value) or feedback_value == '':
                    status = f"⚠️ No Feedback - Aadhaar: {aadhaar}, Name: {name}, Resources: {resources}, Timestamp: {timestamp}\n"
                elif feedback_value in ['negative', 'bad', 'poor', 'not recieved', 'water, food', 'water, first aid', 'food, first aid', 'water', 'food', 'first aid']:
                    status = f"❌ Suspicious - Aadhaar: {aadhaar}, Name: {name}, Feedback: {feedback_value}, Resources: {resources}, Timestamp: {timestamp}\n"
                else:
                    status = f"✅ Clean - Aadhaar: {aadhaar}, Name: {name}, Feedback: {feedback_value}, Resources: {resources}, Timestamp: {timestamp}\n"
            
                results += status

            if not results:
                results = "No allocation data found."

            text_area.setText(results)

        detect_btn = QPushButton("Run Full Scam Analysis")
        def verify_before_analysis():
            password, ok = QInputDialog.getText(self, "Access Required", "Enter Admin Analysis Password:", QLineEdit.Password)
            if ok:
                if password == "admin@1074":  # ← Replace with your desired secure password
                    detect()
                else:
                    QMessageBox.critical(self, "Access Denied", "Incorrect password. You are not authorized to run scam analysis.")
        
        detect_btn.clicked.connect(verify_before_analysis)


        layout.addWidget(detect_btn)
        layout.addWidget(text_area)
        tab.setLayout(layout)
        return tab


    # === Feedback Analytics Tab ===
    def feedback_analytics_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()

        self.fig_btn = QPushButton("Show Feedback Pie Chart")
        self.fig_btn.clicked.connect(self.verify_before_show_pie_chart)
        layout.addWidget(self.fig_btn)

        tab.setLayout(layout)
        return tab

    def verify_before_show_pie_chart(self):
        password, ok = QInputDialog.getText(self, "Access Required", "Enter Admin Password to View Feedback Analytics:", QLineEdit.Password)
        if ok and password == "admin@1074":  # Set your password here
            self.show_pie_chart()
        else:
            QMessageBox.critical(self, "Access Denied", "Incorrect password.")
            
    def show_pie_chart(self):
        self.user_feedback = load_user_feedback()
        if self.user_feedback.empty:
            QMessageBox.information(self, "No Feedback", "No user feedback available.")
            return

        positive = self.user_feedback["feedback"].str.contains("good|helpful|received all|thank you|water, food, first aid", case=False, na=False).sum()
        negative = len(self.user_feedback) - positive

        labels = ["Positive", "Negative"]
        sizes = [positive, negative]
        colors = ['#4CAF50', '#F44336']

        plt.figure(figsize=(5, 5))
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=140)
        plt.title("User Feedback Analytics")
        plt.show()

    def logout(self):
        self.close()

# === User Feedback Window ===
class UserFeedbackForm(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("User Feedback")
        self.setGeometry(400, 200, 400, 300)

        layout = QVBoxLayout()

        self.aadhaar_input = QLineEdit()
        self.aadhaar_input.setMaxLength(12)
        self.aadhaar_input.setPlaceholderText("Enter your Aadhaar ID")

        self.feedback_input = QTextEdit()
        self.feedback_input.setPlaceholderText("Enter your feedback here")

        btn_verify_face = QPushButton("Verify Face")
        btn_verify_face.clicked.connect(self.verify_user_face)

        btn_submit = QPushButton("Submit Feedback")
        btn_submit.clicked.connect(self.submit_feedback)

        layout.addWidget(QLabel("Aadhaar ID:"))
        layout.addWidget(self.aadhaar_input)
        layout.addWidget(btn_verify_face)
        layout.addWidget(QLabel("Feedback:"))
        layout.addWidget(self.feedback_input)
        layout.addWidget(btn_submit)

        self.setLayout(layout)

    def verify_user_face(self):
        aid = self.aadhaar_input.text().strip()
        if not aid or len(aid) != 12:
            QMessageBox.warning(self, "Error", "Enter valid 12-digit Aadhaar ID.")
            return
        train_face_model(BENEFICIARY_FACE_DIR, BEN_MODEL_FILE, BEN_LABEL_MAP_FILE)
        success, msg = recognize_face(BEN_MODEL_FILE, BEN_LABEL_MAP_FILE, aid)
        if success:
            QMessageBox.information(self, "Verified", "Face verification successful.")
        else:
            QMessageBox.critical(self, "Verification Failed", msg)

    def submit_feedback(self):
        aid = self.aadhaar_input.text().strip()
        fb = self.feedback_input.toPlainText().strip()
        if not aid or len(aid) != 12:
            QMessageBox.warning(self, "Error", "Enter valid Aadhaar ID.")
            return
        if not fb:
            QMessageBox.warning(self, "Error", "Enter feedback.")
            return
        aadhaar_db = load_aadhaar_db()
        if aid not in aadhaar_db.index:
            QMessageBox.warning(self, "Error", "Aadhaar ID not found in database.")
            return
        name = aadhaar_db.loc[aid, "name"]
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        df = load_user_feedback()
        new_row = pd.DataFrame([[aid, name, fb, now]], columns=df.columns)
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(USER_FEEDBACK_FILE, index=False)
        QMessageBox.information(self, "Thank you", "Feedback submitted successfully.")
        self.aadhaar_input.clear()
        self.feedback_input.clear()

# === Main Window - Login & Navigation ===
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Aadhaar Disaster Relief System")
        self.setGeometry(400, 200, 400, 300)
        layout = QVBoxLayout()

        admin_btn = QPushButton("Admin Login")
        admin_btn.clicked.connect(self.admin_login)

        user_btn = QPushButton("User Feedback Login")
        user_btn.clicked.connect(self.user_feedback_login)

        layout.addWidget(admin_btn)
        layout.addWidget(user_btn)

        self.setLayout(layout)

    def admin_login(self):
        dlg = AdminLogin()
        if dlg.exec_() == QDialog.Accepted:
            dashboard = AdminDashboard(dlg.username_input.text().strip())
            dashboard.show()
            dashboard.exec_ = lambda *args, **kwargs: None  # to avoid exec error on QWidget
            self.hide()

    def user_feedback_login(self):
        fb_form = UserFeedbackForm()
        fb_form.show()
        fb_form.exec_ = lambda *args, **kwargs: None  # to avoid exec error on QWidget
        self.hide()

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    dark_palette = app.palette()
    dark_palette.setColor(app.palette().Window, Qt.black)
    dark_palette.setColor(app.palette().WindowText, Qt.white)
    dark_palette.setColor(app.palette().Base, Qt.black)
    dark_palette.setColor(app.palette().AlternateBase, Qt.gray)
    dark_palette.setColor(app.palette().ToolTipBase, Qt.white)
    dark_palette.setColor(app.palette().ToolTipText, Qt.white)
    dark_palette.setColor(app.palette().Text, Qt.white)
    dark_palette.setColor(app.palette().Button, Qt.black)
    dark_palette.setColor(app.palette().ButtonText, Qt.white)
    dark_palette.setColor(app.palette().BrightText, Qt.red)
    dark_palette.setColor(app.palette().Link, Qt.blue)
    app.setPalette(dark_palette)

    main_win = MainWindow()
    main_win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    app = QApplication(sys.argv)
    login = AdminLogin()
    if login.exec_() == QDialog.Accepted:
        dashboard = AdminDashboard(login.username_input.text().strip())
        dashboard.show()
        sys.exit(app.exec_())