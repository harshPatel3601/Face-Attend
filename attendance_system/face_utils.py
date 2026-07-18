import cv2
import os
import numpy as np
from django.conf import settings
from django.contrib.auth.models import User

# =========================
# PATHS
# =========================
DATASET_PATH = os.path.join(settings.BASE_DIR, "dataset")
TRAINER_PATH = os.path.join(settings.BASE_DIR, "trainer")

os.makedirs(DATASET_PATH, exist_ok=True)
os.makedirs(TRAINER_PATH, exist_ok=True)

# =========================
# AUTO CAMERA DETECTION
# =========================
def get_camera():
    for i in range(5):
        # CAP_DSHOW is faster on Windows and prevents focus delay
        cam = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cam.isOpened():
            # Warm-up frames to auto-adjust brightness
            for _ in range(10): cam.read() 
            return cam
    return None

# =========================
# FACE CAPTURE (SureScan)
# =========================
def capture_faces(student_id, sample_count=50):
    user_folder = os.path.join(DATASET_PATH, str(student_id))
    
    # Skip if dataset already exists
    if os.path.exists(user_folder) and len(os.listdir(user_folder)) >= sample_count:
        return "EXISTING"

    os.makedirs(user_folder, exist_ok=True)
    
    # Ensure you have opencv-contrib-python installed for this
    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    
    cam = get_camera()
    if cam is None: return "NO_CAM"

    window = "Face Track - Face Capture"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 800, 600)
    
    # --- WINDOW PRIORITY ---
    cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)

    count = 0
    frame_skip = 0

    while True:
        ret, img = cam.read()
        if not ret: break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            frame_skip += 1
            # Capture every 3rd frame to ensure variety in angles
            if frame_skip % 3 == 0:
                count += 1
                face_img = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
                cv2.imwrite(os.path.join(user_folder, f"{count}.jpg"), face_img)
            
            cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

        cv2.putText(img, f"Student ID: {student_id} | Progress: {count}/{sample_count}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, "Keep moving your head slightly...", (20, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow(window, img)
        
        # Break on 'q' or when samples are full
        if cv2.waitKey(1) & 0xFF == ord('q') or count >= sample_count:
            break

    cam.release()
    cv2.destroyAllWindows()
    return "SUCCESS"

# =========================
# TRAIN MODEL
# =========================
def train_model():
    # Requires opencv-contrib-python
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, ids = [], []

    if not os.path.exists(DATASET_PATH):
        return

    for sid in os.listdir(DATASET_PATH):
        folder = os.path.join(DATASET_PATH, sid)
        if not os.path.isdir(folder): continue
        
        for img_name in os.listdir(folder):
            path = os.path.join(folder, img_name)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                ids.append(int(sid))

    if len(faces) > 0:
        recognizer.train(faces, np.array(ids))
        recognizer.save(os.path.join(TRAINER_PATH, "trainer.yml"))
        print(f"✅ Model trained with {len(faces)} images.")

# =========================
# RECOGNITION & ATTENDANCE
# =========================
def recognize_and_mark(mark_callback):
    trainer_file = os.path.join(TRAINER_PATH, "trainer.yml")
    if not os.path.exists(trainer_file): 
        print("❌ Trainer file not found. Please capture faces first.")
        return set()

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(trainer_file)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    cam = get_camera()
    if cam is None: return set()

    window = "Face Track - AI Attendance"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 800, 600) 
    
    # --- WINDOW PRIORITY ---
    cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
    
    detected_ids = set()

    while True:
        ret, img = cam.read()
        if not ret: break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_img = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
            student_id, confidence = recognizer.predict(face_img)

            # Lower confidence score means higher accuracy in LBPH
            if confidence < 50:
                try:
                    student_user = User.objects.get(id=student_id)
                    name = student_user.get_full_name() or student_user.username
                    # ... more code ...
                    color, label = (0, 255, 0), f"{name} ({round(100 - confidence)}%)"
                    
                    if student_id not in detected_ids:
                        # This triggers the Django logic to save the record
                        mark_callback(student_id, status='Present')
                        detected_ids.add(student_id)
                    
                    color, label = (0, 255, 0), f"{name} ({round(100 - confidence)}%)"
                except User.DoesNotExist:
                    color, label = (0, 255, 255), "Unknown ID"
            else:
                color, label = (0, 0, 255), "Analyzing..."

            cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
            cv2.putText(img, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow(window, img)
        
        # Stop if 'q' is pressed or window is closed
        if cv2.waitKey(1) & 0xFF == ord('q') or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break

    cam.release()
    cv2.destroyAllWindows()
    return detected_ids