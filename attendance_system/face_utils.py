from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import logging
import os
import shutil
import tempfile
import time
from urllib.parse import urlparse
import urllib.request

from django.conf import settings

logger = logging.getLogger(__name__)

MODEL_FOLDER = 'trainer'
MODEL_PUBLIC_ID_GZ = 'trainer/trainer.yml.gz'
MODEL_PUBLIC_ID_LEGACY = 'trainer/trainer'
VERSION_CHECK_TTL_SECONDS = 30.0
ALLOWED_CLOUDINARY_HOSTS = ('res.cloudinary.com', 'api.cloudinary.com')
MAX_CLOUD_FETCH_BYTES = 25 * 1024 * 1024  # 25 MB safety cap

_face_detector_cache = None
_cloudinary_ready = False
_recognizer_cache = None
_cached_model_version = None
_last_version_check = 0.0


def _get_face_detector():
    """Lazy-load OpenCV and the Haar Cascade detector only when AI endpoints execute."""
    global _face_detector_cache
    if _face_detector_cache is None:
        import cv2

        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        _face_detector_cache = cv2.CascadeClassifier(cascade_path)
    return _face_detector_cache


def _ensure_cloudinary():
    """Lazy-import and configure Cloudinary SDK once on first AI operation."""
    global _cloudinary_ready
    import cloudinary
    import cloudinary.api
    import cloudinary.uploader

    if not _cloudinary_ready:
        cloud_name = getattr(settings, 'CLOUDINARY_CLOUD_NAME', '') or os.environ.get(
            'CLOUDINARY_CLOUD_NAME', ''
        )
        api_key = getattr(settings, 'CLOUDINARY_API_KEY', '') or os.environ.get(
            'CLOUDINARY_API_KEY', ''
        )
        api_secret = getattr(settings, 'CLOUDINARY_API_SECRET', '') or os.environ.get(
            'CLOUDINARY_API_SECRET', ''
        )
        if cloud_name and api_key and api_secret:
            cloudinary.config(
                cloud_name=cloud_name,
                api_key=api_key,
                api_secret=api_secret,
                secure=True,
            )
        elif os.environ.get('CLOUDINARY_URL'):
            cloudinary.config(secure=True)
        _cloudinary_ready = True

    return cloudinary, cloudinary.api, cloudinary.uploader


def _is_cloudinary_configured() -> bool:
    """Return True if Cloudinary credentials are configured."""
    cloudinary, _, _ = _ensure_cloudinary()
    cfg = cloudinary.config()
    return bool(cfg.cloud_name and cfg.api_key and cfg.api_secret)


def _get_model_paths() -> tuple[str, str]:
    """Return cross-platform temporary paths for uncompressed and gzipped LBPH models."""
    tmp_dir = tempfile.gettempdir()
    return (
        os.path.join(tmp_dir, 'face_track_trainer.yml'),
        os.path.join(tmp_dir, 'face_track_trainer.yml.gz'),
    )


def _prepare_face(gray_img, rect: tuple[int, int, int, int]):
    """Crop, resize to 200x200, and histogram-equalize a face ROI."""
    import cv2

    x, y, w, h = rect
    cropped = gray_img[y : y + h, x : x + w]
    resized = cv2.resize(cropped, (200, 200))
    return cv2.equalizeHist(resized)


def _invalidate_recognizer_cache() -> None:
    """Clear in-memory recognizer cache."""
    global _recognizer_cache, _cached_model_version, _last_version_check
    _recognizer_cache = None
    _cached_model_version = None
    _last_version_check = 0.0


# =========================
# FACE CAPTURE (Web-Based)
# =========================
def process_single_capture_frame(img, student_id: int, count: int) -> bool:
    """
    Detect the primary face in a frame, normalize it, and upload it to Cloudinary.
    Returns True if a face was detected and uploaded, False otherwise.
    """
    if img is None or not _is_cloudinary_configured():
        return False

    import cv2

    _, _, uploader = _ensure_cloudinary()
    detector = _get_face_detector()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(40, 40),
    )

    if len(faces) == 0:
        return False

    # Choose the largest detected face to avoid background false positives
    largest_face = max(faces, key=lambda rect: int(rect[2]) * int(rect[3]))
    face_img = _prepare_face(gray, tuple(int(v) for v in largest_face))

    success, buffer = cv2.imencode('.jpg', face_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        return False

    uploader.upload(
        buffer.tobytes(),
        folder=f'dataset/{student_id}',
        public_id=str(count),
        overwrite=True,
        invalidate=True,
    )
    return True


# =========================
# TRAIN MODEL
# =========================
def _list_all_dataset_resources() -> list[dict]:
    """Fetch all Cloudinary dataset image resources using cursor pagination."""
    _, api, _ = _ensure_cloudinary()
    all_resources: list[dict] = []
    next_cursor = None

    while True:
        params = {
            'type': 'upload',
            'prefix': 'dataset/',
            'max_results': 500,
        }
        if next_cursor:
            params['next_cursor'] = next_cursor

        response = api.resources(**params)
        batch = response.get('resources', [])
        all_resources.extend(batch)

        next_cursor = response.get('next_cursor')
        if not next_cursor:
            break

    return all_resources


def _validate_cloudinary_url(url: str) -> None:
    """Allow only HTTPS URLs hosted on trusted Cloudinary endpoints (SSRF protection)."""
    if not isinstance(url, str):
        raise ValueError('Untrusted remote asset URL.')
    parsed = urlparse(url.strip())
    host = (parsed.hostname or '').lower()
    if parsed.scheme != 'https' or host not in ALLOWED_CLOUDINARY_HOSTS:
        raise ValueError('Untrusted remote asset URL.')


def _fetch_trusted_cloudinary_bytes(url: str, timeout: int = 10) -> bytes:
    """Fetch remote Cloudinary bytes after strict scheme, host, redirect, and size checks."""
    _validate_cloudinary_url(url)
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        _validate_cloudinary_url(resp.geturl())
        payload = resp.read(MAX_CLOUD_FETCH_BYTES + 1)
    if len(payload) > MAX_CLOUD_FETCH_BYTES:
        raise ValueError('Remote asset exceeds maximum allowed size.')
    return payload


def _download_dataset_sample(res: dict):
    """Download and normalize a single Cloudinary face sample."""
    import cv2
    import numpy as np

    public_id = res.get('public_id', '')
    parts = public_id.split('/')
    if len(parts) < 3 or not parts[1].isdigit():
        return None

    sid = int(parts[1])
    url = res.get('secure_url')
    if not url:
        return None

    try:
        raw_bytes = _fetch_trusted_cloudinary_bytes(url, timeout=10)
        arr = np.asarray(bytearray(raw_bytes), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        if img.shape != (200, 200):
            img = cv2.resize(img, (200, 200))
        return sid, cv2.equalizeHist(img)
    except Exception as exc:
        logger.warning('Skipping invalid dataset image sample (%s)', type(exc).__name__)
        return None


def train_model() -> tuple[bool, str]:
    """
    Download dataset images from Cloudinary, train LBPH, and upload a gzipped
    model (trainer.yml.gz) to keep storage well within Cloudinary/Vercel limits.
    Returns (success, message).
    """
    if not _is_cloudinary_configured():
        return False, 'Cloudinary credentials are not configured.'

    import cv2
    import numpy as np

    _, _, uploader = _ensure_cloudinary()

    try:
        image_list = _list_all_dataset_resources()
    except Exception as exc:
        logger.warning('Failed to list Cloudinary dataset resources: %s', type(exc).__name__)
        return False, 'Could not reach Cloudinary dataset. Check configuration and network.'

    if not image_list:
        return False, 'No captured face images found in cloud dataset.'

    faces = []
    ids: list[int] = []

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_download_dataset_sample, res) for res in image_list]
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                sid, img = result
                faces.append(img)
                ids.append(sid)

    if not faces:
        return False, 'No valid face images could be decoded for training.'

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(ids, dtype=np.int32))

    tmp_yml, tmp_gz = _get_model_paths()
    try:
        recognizer.save(tmp_yml)
        with open(tmp_yml, 'rb') as f_in, gzip.open(tmp_gz, 'wb', compresslevel=6) as f_out:
            shutil.copyfileobj(f_in, f_out)

        uploader.upload(
            tmp_gz,
            folder=MODEL_FOLDER,
            public_id='trainer.yml.gz',
            resource_type='raw',
            overwrite=True,
            invalidate=True,
        )
    finally:
        for tmp_path in (tmp_yml, tmp_gz):
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    _invalidate_recognizer_cache()
    student_count = len(set(ids))
    return True, f'AI Model trained with {len(faces)} images across {student_count} student(s).'


# =========================
# RECOGNITION (Web-Based)
# =========================
def _fetch_cloud_model_meta() -> tuple[str | None, str | None, bool, str | None]:
    """
    Return (download_url, version_tag, is_gzipped, public_id) for the latest trained
    model in Cloudinary, using authenticated private_download_url so raw delivery
    works even when public raw delivery is restricted on Cloudinary free accounts.
    """
    cloudinary, api, _ = _ensure_cloudinary()
    for public_id, is_gz in (
        (MODEL_PUBLIC_ID_GZ, True),
        ('trainer/trainer.yml', False),
        (MODEL_PUBLIC_ID_LEGACY, False),
    ):
        try:
            res = api.resource(public_id, resource_type='raw')
            version_tag = str(res.get('version') or res.get('etag') or '')
            download_url = cloudinary.utils.private_download_url(
                public_id,
                '',
                resource_type='raw',
                type='upload',
            )
            return download_url, version_tag, is_gz, public_id
        except Exception:
            continue
    return None, None, False, None


def get_trained_recognizer():
    """
    Load the trained LBPH recognizer into memory, refreshing from Cloudinary
    when a newer model version is published.
    """
    global _recognizer_cache, _cached_model_version, _last_version_check

    if not _is_cloudinary_configured():
        return None

    import cv2

    now = time.monotonic()
    if _recognizer_cache is not None and (now - _last_version_check) < VERSION_CHECK_TTL_SECONDS:
        return _recognizer_cache

    url, version_tag, is_gz, _ = _fetch_cloud_model_meta()
    _last_version_check = now
    if not url:
        return _recognizer_cache

    if _recognizer_cache is not None and version_tag and version_tag == _cached_model_version:
        return _recognizer_cache

    tmp_yml, tmp_gz = _get_model_paths()
    local_path = tmp_gz if is_gz else tmp_yml

    try:
        model_bytes = _fetch_trusted_cloudinary_bytes(url, timeout=15)
        with open(local_path, 'wb') as out:
            out.write(model_bytes)
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(local_path)
        _recognizer_cache = recognizer
        _cached_model_version = version_tag
        return _recognizer_cache
    except Exception as exc:
        logger.warning('Error loading trainer file (%s)', type(exc).__name__)
        return None


def process_single_recognition_frame(img) -> list[int]:
    """
    Detect faces in a frame and return a list of recognized student user IDs
    sorted from best confidence (lowest LBPH distance) to worst.
    """
    if img is None:
        return []

    recognizer = get_trained_recognizer()
    if recognizer is None:
        return []

    import cv2

    detector = _get_face_detector()
    threshold = float(getattr(settings, 'FACE_CONFIDENCE_THRESHOLD', 75.0))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(40, 40),
    )

    best_by_student: dict[int, float] = {}
    for rect in faces:
        face_img = _prepare_face(gray, tuple(int(v) for v in rect))
        student_id, confidence = recognizer.predict(face_img)
        if confidence < threshold:
            sid = int(student_id)
            if sid not in best_by_student or confidence < best_by_student[sid]:
                best_by_student[sid] = float(confidence)

    return [sid for sid, _ in sorted(best_by_student.items(), key=lambda item: item[1])]


def verify_student_face_in_frame(img, expected_student_id: int) -> str:
    """
    Reuse the existing LBPH recognizer and Haar detector to verify a single student.
    Returns one of: 'matched', 'mismatch', 'no_face', 'no_model'.
    """
    if img is None:
        return 'no_face'

    recognizer = get_trained_recognizer()
    if recognizer is None:
        return 'no_model'

    import cv2

    detector = _get_face_detector()
    threshold = float(getattr(settings, 'FACE_CONFIDENCE_THRESHOLD', 75.0))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(40, 40),
    )
    if len(faces) == 0:
        return 'no_face'

    for rect in faces:
        face_img = _prepare_face(gray, tuple(int(v) for v in rect))
        student_id, confidence = recognizer.predict(face_img)
        if int(student_id) == int(expected_student_id) and float(confidence) < threshold:
            return 'matched'

    return 'mismatch'
