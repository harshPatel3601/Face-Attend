import cv2
import os
import numpy as np
import urllib.request  # To read images back from the cloud for training
import cloudinary
import cloudinary.uploader
import cloudinary.api
from django.conf import settings
from django.contrib.auth.models import User

# =========================
# PATHS (Bypassed but kept for compatibility)
# =========================
DATASET_PATH = os.path.join(settings.BASE_DIR, "dataset")
TRAINER_PATH = os.path.join(settings.BASE_DIR, "trainer")

# =========================
# AUTO CAMERA DETECTION
# =========================
def get_camera():
    for i in range(5):
        cam = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cam.isOpened():
            for _ in range(10): cam.read() 
            return cam
    return None

# =========================
# FACE CAPTURE (SureScan)
# =========================
def capture_faces(student_id, sample_count=50):
    # Check existing files inside a cloud folder prefix using the Cloudinary API
    try:
        existing_resources = cloudinary.api.resources(
            type="upload", 
            prefix=f"dataset/{student_id}/"
        )
        if len(existing_resources.get('resources', [])) >= sample_count:
            return "EXISTING"
    except Exception:
        pass # If the folder doesn't exist yet, continue

    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    
    cam = get_camera()
    if cam is None: return "NO_CAM"

    window = "Face Track - Face Capture"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 800, 600) 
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
            if frame_skip % 3 == 0:
                count += 1
                face_img = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
                
                # --- CLOUDINARY UPLOAD CHANGE ---
                # Convert OpenCV array into a raw JPEG memory buffer
                success, buffer = cv2.imencode('.jpg', face_img)
                if success:
                    byte_im = buffer.tobytes()
                    # Upload directly from bytes into Cloudinary (creates path automatically)
                    cloudinary.uploader.upload(
                        byte_im,
                        folder=f"dataset/{student_id}",
                        public_id=f"{count}"
                    )
            
            cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

        cv2.putText(img, f"Student ID: {student_id} | Progress: {count}/{sample_count}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, "Keep moving your head slightly...", (20, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow(window, img)
        
        if cv2.waitKey(1) & 0xFF == ord('q') or count >= sample_count:
            break

    cam.release()
    cv2.destroyAllWindows()
    return "SUCCESS"

# =========================
# TRAIN MODEL
# =========================
def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, ids = [], []

    # Get a list of all images stored under the 'dataset/' folder in Cloudinary
    try:
        resources = cloudinary.api.resources(type="upload", prefix="dataset/", max_results=500)
        image_list = resources.get('resources', [])
    except Exception:
        print("❌ Cloud storage dataset empty or unreachable.")
        return

    for res in image_list:
        # Extract student ID out of the path 'dataset/{student_id}/{count}'
        public_id = res['public_id']
        parts = public_id.split('/')
        if len(parts) < 3: continue
        
        sid = parts[1]
        url = res['secure_url']
        
        # --- CLOUDINARY DOWNLOAD CHANGE ---
        # Fetch the image file back from the cloud over HTTP into memory
        try:
            req = urllib.request.urlopen(url)
            arr = np.asarray(bytearray(req.read()), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            
            if img is not None:
                faces.append(img)
                ids.append(int(sid))
        except Exception as e:
            print(f"Skipping corrupt image {url}: {e}")

    if len(faces) > 0:
        recognizer.train(faces, np.array(ids))
        
        # --- SAVE TRAINER FILE TO CLOUDINARY VIA /tmp ---
        # Vercel needs a quick physical staging ground to dump the .yml before upload
        temp_yml = "/tmp/trainer.yml"
        recognizer.save(temp_yml)
        
        cloudinary.uploader.upload(
            temp_yml,
            folder="trainer",
            public_id="trainer",
            resource_type="raw"  # Allows saving non-image extensions like .yml
        )
        print(f"✅ Model trained with {len(faces)} cloud images and saved to Cloudinary.")

# =========================
# RECOGNITION & ATTENDANCE
# =========================
def recognize_and_mark(mark_callback):
    # --- DOWNLOAD TRAINER FILE FROM CLOUDINARY ---
    temp_yml = "/tmp/trainer.yml"
    try:
        # Find the raw trainer resource URL from Cloudinary
        res = cloudinary.api.resource("trainer/trainer", resource_type="raw")
        url = res['secure_url']
        urllib.request.urlretrieve(url, temp_yml)
    except Exception:
        print("❌ Cloud Trainer file not found. Please capture faces first.")
        return set()

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(temp_yml)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    cam = get_camera()
    if cam is None: return set()

    window = "Face Track - AI Attendance"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 800, 600) 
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

            if confidence < 50:
                try:
                    student_user = User.objects.get(id=student_id)
                    name = student_user.get_full_name() or student_user.username
                    color, label = (0, 255, 0), f"{name} ({round(100 - confidence)}%)"
                    
                    if student_id not in detected_ids:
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
        
        if cv2.waitKey(1) & 0xFF == ord('q') or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break

    cam.release()
    cv2.destroyAllWindows()
    return detected_ids