import math
from urllib.parse import parse_qs, urlparse

from django.core import signing

EARTH_RADIUS_METERS = 6_371_000.0
QR_TOKEN_SALT = 'surescan-session-qr'
GPS_PROOF_SALT = 'surescan-gps-proof'


def haversine_distance_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in meters between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * (math.sin(d_lambda / 2.0) ** 2)
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_METERS * c


def validate_gps_coordinates(
    raw_lat,
    raw_lon,
    raw_accuracy=None,
    require_accuracy: bool = True,
) -> tuple[float, float, float | None]:
    """Validate latitude, longitude, and GPS accuracy values from client payloads."""
    try:
        lat = float(raw_lat)
        lon = float(raw_lon)
    except (TypeError, ValueError) as exc:
        raise ValueError('Invalid latitude or longitude format.') from exc

    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ValueError('Coordinates must be finite numbers.')
    if lat < -90.0 or lat > 90.0:
        raise ValueError('Latitude must be between -90 and 90.')
    if lon < -180.0 or lon > 180.0:
        raise ValueError('Longitude must be between -180 and 180.')

    accuracy = None
    if raw_accuracy is not None and raw_accuracy != '':
        try:
            accuracy = float(raw_accuracy)
        except (TypeError, ValueError) as exc:
            raise ValueError('Invalid GPS accuracy value.') from exc
        if not math.isfinite(accuracy) or accuracy < 0:
            raise ValueError('GPS accuracy must be a non-negative number.')
    elif require_accuracy:
        raise ValueError('GPS accuracy information is required.')

    return lat, lon, accuracy


def verify_student_location_against_classroom(
    classroom,
    lat: float,
    lon: float,
    accuracy: float | None,
) -> tuple[bool, float, str]:
    """
    Validate student distance and GPS accuracy against a classroom's settings.
    Returns (passed, distance_meters, message).
    """
    distance = round(
        haversine_distance_meters(
            lat,
            lon,
            float(classroom.latitude),
            float(classroom.longitude),
        ),
        2,
    )

    if accuracy is None or accuracy > float(classroom.max_gps_accuracy_meters):
        return False, distance, 'GPS accuracy is insufficient.'

    if distance > float(classroom.allowed_radius_meters):
        return False, distance, 'You are outside the classroom attendance area.'

    return True, distance, 'Location verified successfully.'


def sign_session_qr_token(session) -> str:
    """Create a tamper-proof signed QR token bound to an AttendanceSession."""
    signer = signing.TimestampSigner(salt=QR_TOKEN_SALT)
    return signer.sign(f'{session.id}:{session.session_token}')


def extract_qr_token(raw_input: str) -> str:
    """Extract the signed token whether given directly or embedded in a URL."""
    text = (raw_input or '').strip()
    if not text:
        return ''
    if text.startswith(('http://', 'https://', '/')):
        parsed = urlparse(text)
        qs = parse_qs(parsed.query)
        token_list = qs.get('token') or qs.get('t')
        if token_list:
            return token_list[0].strip()
    return text


def parse_session_qr_token(raw_input: str, max_age_seconds: int = 86400) -> tuple[int, str] | None:
    """Verify signed QR token signature and return (session_id, session_uuid_str) or None."""
    token = extract_qr_token(raw_input)
    if not token:
        return None
    signer = signing.TimestampSigner(salt=QR_TOKEN_SALT)
    try:
        unsigned = signer.unsign(token, max_age=max_age_seconds)
        sid_str, token_uuid = unsigned.split(':', 1)
        return int(sid_str), token_uuid
    except Exception:
        return None


def sign_location_proof(
    student_id: int,
    session_id: int,
    lat: float,
    lon: float,
    distance: float,
    accuracy: float,
) -> str:
    """Create a short-lived signed proof that backend GPS verification passed."""
    payload = {
        'uid': int(student_id),
        'sid': int(session_id),
        'lat': float(lat),
        'lon': float(lon),
        'dist': float(distance),
        'acc': float(accuracy),
    }
    return signing.dumps(payload, salt=GPS_PROOF_SALT)


def verify_location_proof(
    proof_token: str,
    student_id: int,
    session_id: int,
    max_age_seconds: int = 300,
) -> dict | None:
    """Verify server-issued GPS proof belongs to this student and session and has not expired."""
    if not proof_token:
        return None
    try:
        data = signing.loads(proof_token, salt=GPS_PROOF_SALT, max_age=max_age_seconds)
    except Exception:
        return None
    if data.get('uid') != int(student_id) or data.get('sid') != int(session_id):
        return None
    return data
