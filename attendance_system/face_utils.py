import cv2
import os
import numpy as np
import urllib.request
import cloudinary
import cloudinary.uploader
import cloudinary.api
from django.conf import settings

# Load the face detector once globally to save processing time
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(FACE_CASCADE_PATH)

# Global variable to keep the AI model in memory so we don't load it every frame
_recognizer_cache = None

# =========================
# FACE CAPTURE (Web-Based)
# =========================
def process_single_capture_frame(img, student_id, count):
    """
    Receives a single frame from the frontend, detects a face, 
    crops it, and uploads it directly to Cloudinary.
    Returns True if a face was captured and uploaded, False otherwise.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Lowering minSize to (40, 40) so it catches faces further away from the phone!
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(40, 40))    
    
    if len(faces) == 0:
        return False

    # Take the first face found in the frame
    (x, y, w, h) = faces[0]
    face_img = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
    
    # Convert OpenCV array into a raw JPEG memory buffer
    success, buffer = cv2.imencode('.jpg', face_img)
    if success:
        byte_im = buffer.tobytes()
        # Upload directly from bytes into Cloudinary
        cloudinary.uploader.upload(
            byte_im,
            folder=f"dataset/{student_id}",
            public_id=f"{count}"
        )
        return True
        
    return False

# =========================
# TRAIN MODEL (Unchanged)
# =========================
def train_model():
    """
    Downloads dataset from Cloudinary, trains the model, and uploads trainer.yml.
    """
    global _recognizer_cache
    
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, ids = [], []

    try:
        resources = cloudinary.api.resources(type="upload", prefix="dataset/", max_results=500)
        image_list = resources.get('resources', [])
    except Exception:
        print("❌ Cloud storage dataset empty or unreachable.")
        return

    for res in image_list:
        public_id = res['public_id']
        parts = public_id.split('/')
        if len(parts) < 3: continue
        
        sid = parts[1]
        url = res['secure_url']
        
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
        
        # Save locally to Vercel's temporary storage
        temp_yml = "/tmp/trainer.yml"
        recognizer.save(temp_yml)
        
        cloudinary.uploader.upload(
            temp_yml,
            folder="trainer",
            public_id="trainer",
            resource_type="raw"
        )
        print(f"✅ Model trained with {len(faces)} cloud images and saved to Cloudinary.")
        
        # Clear the cache so the next recognition frame loads the newly trained model
        _recognizer_cache = None

# =========================
# RECOGNITION (Web-Based)
# =========================
def get_trained_recognizer():
    """
    Helper function to load the trainer file from Cloudinary ONLY if it's 
    not already downloaded to /tmp/. Keeps it in memory for fast access.
    """
    global _recognizer_cache
    if _recognizer_cache is not None:
        return _recognizer_cache

    temp_yml = "/tmp/trainer.yml"
    
    # If the file isn't physically on the Vercel server, fetch it from Cloudinary
    if not os.path.exists(temp_yml):
        try:
            res = cloudinary.api.resource("trainer/trainer", resource_type="raw")
            url = res['secure_url']
            urllib.request.urlretrieve(url, temp_yml)
        except Exception as e:
            print(f"❌ Cloud Trainer file not found. Please train model first. Error: {e}")
            return None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    try:
        recognizer.read(temp_yml)
        _recognizer_cache = recognizer
        return _recognizer_cache
    except Exception as e:
        print(f"Error reading trainer file: {e}")
        return None

def process_single_recognition_frame(img):
    """
    Receives a single frame from the frontend, runs prediction, 
    and returns the student_id if recognized.
    """
    recognizer = get_trained_recognizer()
    if recognizer is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Lowering minSize to (40, 40) so it catches faces further away from the phone!
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(40, 40))    
    for (x, y, w, h) in faces:
        face_img = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
        student_id, confidence = recognizer.predict(face_img)

        # Confidence < 50 means it's a good match (lower is better in LBPH)
        if confidence < 80:
            return student_id
            
    return None