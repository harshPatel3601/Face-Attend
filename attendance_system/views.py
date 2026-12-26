import base64
from datetime import timedelta
from decimal import Decimal
from functools import wraps
import io
import json

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import logout
from django.contrib.auth import views as auth_views
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.core.paginator import Paginator
from django.db import transaction
from django.db.models import Count, Q
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from .forms import AttendanceSessionForm, ClassroomForm, RegistrationForm
from .geo_utils import (
    parse_session_qr_token,
    sign_location_proof,
    sign_session_qr_token,
    validate_gps_coordinates,
    verify_location_proof,
    verify_student_location_against_classroom,
)
from .models import (
    Attendance,
    AttendanceSession,
    AttendanceVerificationLog,
    Classroom,
    Subject,
    UserProfile,
)
from .qr_utils import generate_qr_svg
from .security import check_rate_limit, get_client_ip, rate_limit, reset_rate_limit

MAX_JSON_BODY_BYTES = 2 * 1024 * 1024  # 2 MB
MAX_DECODED_IMAGE_BYTES = 1536 * 1024  # 1.5 MB
MAX_IMAGE_DIMENSION = 1920
ALLOWED_IMAGE_PREFIXES = (
    'data:image/jpeg;base64,',
    'data:image/jpg;base64,',
    'data:image/png;base64,',
    'data:image/webp;base64,',
)


def _get_user_profile(user) -> UserProfile | None:
    """Safely return UserProfile for a user, or None if missing."""
    try:
        return user.userprofile
    except UserProfile.DoesNotExist:
        return None


def _is_json_request(request) -> bool:
    """Return True when the client sent or expects JSON."""
    return (
        request.content_type == 'application/json'
        or 'application/json' in request.headers.get('Accept', '')
    )


def _role_required(expected_role: str):
    """Ensure the authenticated user holds a UserProfile matching expected_role."""

    def decorator(view_func):
        @login_required
        @wraps(view_func)
        def _wrapped(request, *args, **kwargs):
            profile = _get_user_profile(request.user)
            if profile is None:
                if _is_json_request(request):
                    return JsonResponse(
                        {'status': 'error', 'message': 'User profile not found.'}, status=403
                    )
                return render(request, 'error.html', {'message': 'Profile not found.'}, status=403)

            if profile.user_type != expected_role:
                if _is_json_request(request):
                    return JsonResponse(
                        {'status': 'error', 'message': f'{expected_role} access required.'},
                        status=403,
                    )
                return redirect('dashboard')

            return view_func(request, *args, **kwargs)

        return _wrapped

    return decorator


professor_required = _role_required('Professor')
student_required = _role_required('Student')


def _get_professor_subject(professor_user: User, subject_id=None) -> Subject:
    """Return the requested Subject owned by professor_user, or create/return a default."""
    qs = Subject.objects.filter(professor=professor_user).order_by('id')
    if subject_id:
        try:
            selected = qs.filter(id=int(subject_id)).first()
            if selected is not None:
                return selected
        except (TypeError, ValueError):
            pass

    subject = qs.first()
    if subject is None:
        subject, _ = Subject.objects.get_or_create(name='General', professor=professor_user)
    return subject


def _parse_json_dict(request) -> dict:
    """Parse JSON request body into a dict with payload size protection."""
    if len(request.body) > MAX_JSON_BODY_BYTES:
        raise ValueError('Payload exceeds maximum allowed size.')
    try:
        data = json.loads(request.body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError('Invalid JSON payload.') from exc
    if not isinstance(data, dict):
        raise ValueError('Invalid JSON object.')
    return data


def _decode_base64_image(request):
    """Validate payload size/MIME and lazily decode a base64 data-URI image via OpenCV."""
    data = _parse_json_dict(request)

    image_data = data.get('image')
    if not isinstance(image_data, str) or not image_data.startswith(ALLOWED_IMAGE_PREFIXES):
        raise ValueError('Missing or unsupported image format.')

    _, imgstr = image_data.split(';base64,', 1)
    try:
        img_bytes = base64.b64decode(imgstr, validate=True)
    except Exception as exc:
        raise ValueError('Invalid base64 image encoding.') from exc

    if not img_bytes or len(img_bytes) > MAX_DECODED_IMAGE_BYTES:
        raise ValueError('Image size is invalid or too large.')

    import cv2
    import numpy as np

    img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('Could not decode image frame.')

    height, width = img.shape[:2]
    if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise ValueError('Image dimensions exceed allowed limits.')

    return img, data


def _log_verification(
    request,
    student: User,
    session: AttendanceSession | None,
    step: str,
    outcome: str,
    reason: str,
    lat: float | None = None,
    lon: float | None = None,
    distance: float | None = None,
    accuracy: float | None = None,
) -> None:
    """Persist an audit log entry for verification passes and failures."""
    AttendanceVerificationLog.objects.create(
        student=student,
        session=session,
        step=step,
        outcome=outcome,
        reason=reason[:255],
        latitude=Decimal(str(round(lat, 6))) if lat is not None else None,
        longitude=Decimal(str(round(lon, 6))) if lon is not None else None,
        distance_meters=round(distance, 2) if distance is not None else None,
        accuracy_meters=round(accuracy, 2) if accuracy is not None else None,
        ip_address=get_client_ip(request),
    )


def _resolve_active_session_from_token(raw_token: str) -> tuple[AttendanceSession | None, str | None]:
    """Validate QR token signature, existence, and expiration window."""
    parsed = parse_session_qr_token(raw_token)
    if parsed is None:
        return None, 'Invalid or tampered QR code.'

    session_id, token_uuid = parsed
    session = (
        AttendanceSession.objects.select_related('subject', 'classroom', 'professor')
        .filter(id=session_id, session_token=token_uuid)
        .first()
    )
    if session is None:
        return None, 'Attendance session not found.'

    if not session.is_valid_now():
        return session, 'Attendance session has expired or is no longer active.'

    return session, None


# ==========================================
# 1. AUTHENTICATION, LOGOUT & ERROR HANDLERS
# ==========================================


class SecureLoginView(auth_views.LoginView):
    """LoginView with IP + username brute-force rate limiting."""

    template_name = 'login.html'
    redirect_authenticated_user = True

    def post(self, request, *args, **kwargs):
        ip = get_client_ip(request)
        username = (request.POST.get('username') or '').strip().lower()
        identifier = f'{ip}:{username}'

        user_limited, _ = check_rate_limit('login', identifier, limit=5, window_seconds=300)
        ip_limited, _ = check_rate_limit('login_ip', ip, limit=25, window_seconds=300)
        if user_limited or ip_limited:
            form = self.get_form()
            return render(
                request,
                self.template_name,
                {
                    'form': form,
                    'rate_limit_error': 'Too many failed login attempts. Please wait 5 minutes and try again.',
                },
                status=429,
            )

        response = super().post(request, *args, **kwargs)
        if request.user.is_authenticated:
            reset_rate_limit('login', identifier)
        return response


@require_POST
def custom_logout(request):
    """Clear the session via POST and redirect to login."""
    logout(request)
    return redirect('login')


@login_required
def logout_confirm_view(request):
    """Confirmation page before logging out."""
    if request.method == 'POST':
        logout(request)
        return redirect('login')
    return render(request, 'logout_confirm.html')


def register_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        limited, _ = check_rate_limit(
            'register', f'ip:{get_client_ip(request)}', limit=5, window_seconds=600
        )
        if limited:
            return render(
                request,
                '429.html',
                {'message': 'Too many registration attempts. Please try again in 10 minutes.'},
                status=429,
            )
        form = RegistrationForm(request.POST)
        if form.is_valid():
            form.save()
            messages.success(request, 'Account created! Please sign in.')
            return redirect('login')
    else:
        form = RegistrationForm()
    return render(
        request,
        'register.html',
        {
            'form': form,
            'professor_registration_enabled': bool(
                getattr(settings, 'PROFESSOR_REGISTRATION_CODE', '')
            ),
        },
    )


def custom_403_view(request, exception=None):
    return render(request, '403.html', status=403)


def custom_404_view(request, exception=None):
    return render(request, '404.html', status=404)


def custom_500_view(request):
    return render(request, '500.html', status=500)


# ==========================================
# 2. CLASSROOM LOCATION SETTINGS (PROFESSOR)
# ==========================================


@professor_required
@require_http_methods(['GET', 'POST'])
def classroom_settings(request):
    """List saved classrooms and allow professors to create new GPS geofences."""
    if request.method == 'POST':
        form = ClassroomForm(request.POST, professor=request.user)
        if form.is_valid():
            classroom = form.save(commit=False)
            classroom.professor = request.user
            classroom.save()
            messages.success(request, f'Classroom "{classroom.name}" location saved!')
            return redirect('classroom_settings')
    else:
        form = ClassroomForm(professor=request.user)

    classrooms = Classroom.objects.filter(professor=request.user).order_by('name', '-updated_at')
    return render(
        request,
        'classroom_settings.html',
        {
            'form': form,
            'classrooms': classrooms,
            'editing': False,
        },
    )


@professor_required
@require_http_methods(['GET', 'POST'])
def edit_classroom(request, classroom_id):
    """Update an existing classroom's GPS coordinates or allowed radius."""
    classroom = get_object_or_404(Classroom, id=classroom_id, professor=request.user)
    if request.method == 'POST':
        form = ClassroomForm(request.POST, instance=classroom, professor=request.user)
        if form.is_valid():
            form.save()
            messages.success(request, f'Classroom "{classroom.name}" updated!')
            return redirect('classroom_settings')
    else:
        form = ClassroomForm(instance=classroom, professor=request.user)

    classrooms = Classroom.objects.filter(professor=request.user).order_by('name', '-updated_at')
    return render(
        request,
        'classroom_settings.html',
        {
            'form': form,
            'classrooms': classrooms,
            'editing': True,
            'edit_target': classroom,
        },
    )


# ==========================================
# 3. QR ATTENDANCE SESSIONS (PROFESSOR)
# ==========================================


@professor_required
@require_POST
@rate_limit('start_session', limit=30, window_seconds=300, key_by='user')
def start_attendance_session(request):
    """Start a new expiring QR + GPS attendance session for a subject and classroom."""
    form = AttendanceSessionForm(request.POST, professor=request.user)
    if not form.is_valid():
        if not Classroom.objects.filter(professor=request.user).exists():
            messages.warning(request, 'Please save a Classroom Location before starting a session.')
            return redirect('classroom_settings')
        messages.error(request, 'Please choose a valid subject, classroom, and duration.')
        return redirect('dashboard')

    subject = form.cleaned_data['subject']
    classroom = form.cleaned_data['classroom']
    duration = form.cleaned_data['duration_minutes']

    now = timezone.now()
    AttendanceSession.objects.filter(
        professor=request.user,
        subject=subject,
        is_active=True,
    ).update(is_active=False, ended_at=now)

    session = AttendanceSession.objects.create(
        professor=request.user,
        subject=subject,
        classroom=classroom,
        is_active=True,
        started_at=now,
        expires_at=now + timedelta(minutes=duration),
    )
    messages.success(
        request,
        f'Attendance session started for {subject.name} in {classroom.name} (expires in {duration} min).',
    )
    return redirect('session_qr', session_id=session.id)


@professor_required
@require_GET
def session_qr_view(request, session_id):
    """Display the expiring session QR code, classroom geofence, and live attendance."""
    session = get_object_or_404(
        AttendanceSession.objects.select_related('subject', 'classroom'),
        id=session_id,
        professor=request.user,
    )
    token = sign_session_qr_token(session)
    qr_url = request.build_absolute_uri(reverse('student_mark_attendance')) + f'?token={token}'
    qr_svg = generate_qr_svg(qr_url)

    session_logs = list(
        Attendance.objects.filter(session=session)
        .select_related('student', 'student__userprofile')
        .order_by('-marked_at', '-time')
    )
    present_count = sum(1 for row in session_logs if row.status == 'Present')
    failed_attempts = AttendanceVerificationLog.objects.filter(
        session=session, outcome='failed'
    ).count()

    return render(
        request,
        'session_qr.html',
        {
            'session': session,
            'qr_svg': qr_svg,
            'qr_url': qr_url,
            'qr_token': token,
            'session_logs': session_logs,
            'present_count': present_count,
            'failed_attempts': failed_attempts,
        },
    )


@professor_required
@require_GET
@rate_limit('session_live_status', limit=120, window_seconds=60, key_by='user')
def session_live_status(request, session_id):
    """Return JSON live attendance counts and recent records for the professor's active session."""
    session = get_object_or_404(
        AttendanceSession.objects.select_related('classroom', 'subject'),
        id=session_id,
        professor=request.user,
    )
    rows = list(
        Attendance.objects.filter(session=session)
        .select_related('student', 'student__userprofile')
        .order_by('-marked_at', '-time')[:50]
    )
    present_count = Attendance.objects.filter(session=session, status='Present').count()
    failed_count = AttendanceVerificationLog.objects.filter(
        session=session, outcome='failed'
    ).count()

    serialized = []
    for row in rows:
        profile = _get_user_profile(row.student)
        local_time_str = row.time.strftime('%I:%M %p') if row.time else ''
        serialized.append(
            {
                'student_name': row.student.get_full_name() or row.student.username,
                'roll_no': profile.roll_no if profile and profile.roll_no else '-',
                'status': row.status,
                'face_verified': row.face_verified,
                'location_verified': row.location_verified,
                'distance_meters': round(row.distance_meters, 1)
                if row.distance_meters is not None
                else None,
                'time': local_time_str,
            }
        )

    return JsonResponse(
        {
            'is_active': session.is_valid_now(),
            'present_count': present_count,
            'failed_count': failed_count,
            'records': serialized,
        }
    )


@professor_required
@require_POST
@rate_limit('stop_session', limit=30, window_seconds=300, key_by='user')
def stop_attendance_session(request, session_id):
    """Close an active QR attendance session and optionally mark unseen students Absent."""
    session = get_object_or_404(
        AttendanceSession.objects.select_related('subject', 'classroom'),
        id=session_id,
        professor=request.user,
    )
    session.is_active = False
    session.ended_at = timezone.now()
    session.save(update_fields=['is_active', 'ended_at'])

    if request.POST.get('mark_absent') == '1':
        today = timezone.localdate()
        now_dt = timezone.now()
        now_time = timezone.localtime(now_dt).time()
        all_student_ids = list(
            UserProfile.objects.filter(user_type='Student').values_list('user_id', flat=True)
        )
        existing_ids = set(
            Attendance.objects.filter(
                date=today,
                subject=session.subject,
                student_id__in=all_student_ids,
            ).values_list('student_id', flat=True)
        )
        to_create = [
            Attendance(
                student_id=sid,
                date=today,
                subject=session.subject,
                status='Absent',
                time=now_time,
                professor=request.user,
                classroom=session.classroom,
                session=session,
                marked_at=now_dt,
            )
            for sid in all_student_ids
            if sid not in existing_ids
        ]
        if to_create:
            Attendance.objects.bulk_create(to_create, ignore_conflicts=True)
        absent_count = len(to_create)
        messages.success(
            request,
            f'Session closed for {session.subject.name}. Marked {absent_count} unseen student(s) as Absent.',
        )
    else:
        messages.success(request, f'Session closed for {session.subject.name}.')

    return redirect(f"{reverse('dashboard')}?subject_id={session.subject.id}")


# ==========================================
# 4. STUDENT GPS + QR + FACE ATTENDANCE FLOW
# ==========================================


@student_required
@require_GET
def student_mark_attendance(request):
    """Render the multi-step student attendance verification flow (QR -> GPS -> Face)."""
    initial_token = (request.GET.get('token') or '').strip()
    return render(
        request,
        'student_mark_attendance.html',
        {
            'initial_token': initial_token,
        },
    )


@student_required
@require_POST
@rate_limit('student_decode_qr', limit=90, window_seconds=60, key_by='user')
def student_decode_qr_frame(request):
    """Decode a QR code from a webcam frame via OpenCV for browsers lacking BarcodeDetector."""
    try:
        img, _ = _decode_base64_image(request)
    except ValueError as exc:
        return JsonResponse({'status': 'error', 'message': str(exc)}, status=400)

    import cv2

    detector = cv2.QRCodeDetector()
    decoded, _, _ = detector.detectAndDecode(img)
    if not decoded:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        decoded, _, _ = detector.detectAndDecode(gray)
    if decoded:
        return JsonResponse({'status': 'success', 'token': decoded})
    return JsonResponse({'status': 'scanning', 'message': 'Scanning for QR code...'})


@student_required
@require_POST
@rate_limit('student_qr', limit=60, window_seconds=60, key_by='user')
def student_validate_qr(request):
    """Validate scanned session QR token against active session and duplicate status."""
    try:
        data = _parse_json_dict(request)
    except ValueError as exc:
        return JsonResponse({'status': 'error', 'message': str(exc)}, status=400)

    raw_token = (data.get('token') or '').strip()
    session, err = _resolve_active_session_from_token(raw_token)
    if err is not None:
        _log_verification(request, request.user, session, 'qr', 'failed', err)
        return JsonResponse({'status': 'error', 'message': err}, status=400)

    if Attendance.objects.filter(
        student=request.user, session=session, status='Present'
    ).exists():
        msg = 'Attendance already marked.'
        _log_verification(request, request.user, session, 'qr', 'failed', msg)
        return JsonResponse({'status': 'error', 'message': msg}, status=409)

    _log_verification(request, request.user, session, 'qr', 'passed', 'QR validated.')
    return JsonResponse(
        {
            'status': 'success',
            'session_id': session.id,
            'subject': session.subject.name,
            'classroom': session.classroom.name,
            'professor': session.professor.get_full_name() or session.professor.username,
            'allowed_radius_meters': session.classroom.allowed_radius_meters,
            'max_gps_accuracy_meters': session.classroom.max_gps_accuracy_meters,
            'expires_at': session.expires_at.isoformat(),
            'message': 'QR code verified. Checking GPS location...',
        }
    )


@student_required
@require_POST
@rate_limit('student_gps', limit=30, window_seconds=60, key_by='user')
def student_verify_location(request):
    """Validate student GPS coordinates and accuracy via Haversine on the backend."""
    try:
        data = _parse_json_dict(request)
    except ValueError as exc:
        return JsonResponse({'status': 'error', 'message': str(exc)}, status=400)

    raw_token = (data.get('token') or '').strip()
    session, err = _resolve_active_session_from_token(raw_token)
    if err is not None:
        _log_verification(request, request.user, session, 'location', 'failed', err)
        return JsonResponse({'status': 'error', 'message': err}, status=400)

    if Attendance.objects.filter(
        student=request.user, session=session, status='Present'
    ).exists():
        msg = 'Attendance already marked.'
        _log_verification(request, request.user, session, 'location', 'failed', msg)
        return JsonResponse({'status': 'error', 'message': msg}, status=409)

    try:
        lat, lon, accuracy = validate_gps_coordinates(
            data.get('latitude'),
            data.get('longitude'),
            data.get('accuracy'),
            require_accuracy=True,
        )
    except ValueError as exc:
        _log_verification(request, request.user, session, 'location', 'failed', str(exc))
        return JsonResponse({'status': 'error', 'message': str(exc)}, status=400)

    passed, distance, msg = verify_student_location_against_classroom(
        session.classroom, lat, lon, accuracy
    )
    if not passed:
        _log_verification(
            request,
            request.user,
            session,
            'location',
            'failed',
            msg,
            lat=lat,
            lon=lon,
            distance=distance,
            accuracy=accuracy,
        )
        return JsonResponse(
            {
                'status': 'error',
                'message': msg,
                'distance_meters': distance,
                'accuracy_meters': accuracy,
                'allowed_radius_meters': session.classroom.allowed_radius_meters,
                'max_gps_accuracy_meters': session.classroom.max_gps_accuracy_meters,
            },
            status=400,
        )

    proof = sign_location_proof(request.user.id, session.id, lat, lon, distance, accuracy)
    _log_verification(
        request,
        request.user,
        session,
        'location',
        'passed',
        msg,
        lat=lat,
        lon=lon,
        distance=distance,
        accuracy=accuracy,
    )
    return JsonResponse(
        {
            'status': 'success',
            'location_proof': proof,
            'distance_meters': distance,
            'accuracy_meters': accuracy,
            'message': msg,
        }
    )


@student_required
@require_POST
@rate_limit('student_face', limit=40, window_seconds=60, key_by='user')
def student_verify_face_and_mark(request):
    """
    Verify all 8 conditions server-side (student auth, active session, QR token,
    signed GPS proof, radius, accuracy, live face match for request.user, and no duplicate)
    and mark Attendance Present.
    """
    try:
        img, data = _decode_base64_image(request)
    except ValueError as exc:
        return JsonResponse({'status': 'error', 'message': str(exc)}, status=400)

    raw_token = (data.get('token') or '').strip()
    session, err = _resolve_active_session_from_token(raw_token)
    if err is not None:
        _log_verification(request, request.user, session, 'face', 'failed', err)
        return JsonResponse({'status': 'error', 'message': err}, status=400)

    proof_token = (data.get('location_proof') or '').strip()
    proof = verify_location_proof(proof_token, request.user.id, session.id)
    if proof is None:
        msg = 'Location verification missing or expired. Please verify GPS again.'
        _log_verification(request, request.user, session, 'face', 'failed', msg)
        return JsonResponse({'status': 'error', 'message': msg}, status=400)

    lat = float(proof['lat'])
    lon = float(proof['lon'])
    accuracy = float(proof['acc'])
    passed_geo, distance, geo_msg = verify_student_location_against_classroom(
        session.classroom, lat, lon, accuracy
    )
    if not passed_geo:
        _log_verification(
            request,
            request.user,
            session,
            'face',
            'failed',
            geo_msg,
            lat=lat,
            lon=lon,
            distance=distance,
            accuracy=accuracy,
        )
        return JsonResponse({'status': 'error', 'message': geo_msg}, status=400)

    if Attendance.objects.filter(
        student=request.user, session=session, status='Present'
    ).exists():
        msg = 'Attendance already marked.'
        _log_verification(
            request,
            request.user,
            session,
            'submit',
            'failed',
            msg,
            lat=lat,
            lon=lon,
            distance=distance,
            accuracy=accuracy,
        )
        return JsonResponse({'status': 'error', 'message': msg}, status=409)

    from .face_utils import verify_student_face_in_frame

    face_status = verify_student_face_in_frame(img, request.user.id)
    if face_status == 'no_model':
        msg = 'No trained AI model found. Contact your professor.'
        _log_verification(
            request, request.user, session, 'face', 'failed', msg, lat=lat, lon=lon, distance=distance, accuracy=accuracy
        )
        return JsonResponse({'status': 'error', 'message': msg}, status=400)

    if face_status == 'no_face':
        return JsonResponse(
            {'status': 'analyzing', 'message': 'Looking for your face... Look directly at the camera.'}
        )

    if face_status != 'matched':
        msg = 'Face verification failed.'
        _log_verification(
            request,
            request.user,
            session,
            'face',
            'failed',
            msg,
            lat=lat,
            lon=lon,
            distance=distance,
            accuracy=accuracy,
        )
        return JsonResponse({'status': 'error', 'message': msg}, status=400)

    today = timezone.localdate()
    now_dt = timezone.now()
    now_local_time = timezone.localtime(now_dt).time()

    with transaction.atomic():
        Attendance.objects.update_or_create(
            student=request.user,
            subject=session.subject,
            date=today,
            defaults={
                'professor': session.professor,
                'classroom': session.classroom,
                'session': session,
                'time': now_local_time,
                'marked_at': now_dt,
                'status': 'Present',
                'face_verified': True,
                'location_verified': True,
                'student_latitude': Decimal(str(round(lat, 6))),
                'student_longitude': Decimal(str(round(lon, 6))),
                'distance_meters': distance,
                'gps_accuracy_meters': accuracy,
            },
        )
        _log_verification(
            request,
            request.user,
            session,
            'submit',
            'passed',
            'Face verified successfully.',
            lat=lat,
            lon=lon,
            distance=distance,
            accuracy=accuracy,
        )

    return JsonResponse(
        {
            'status': 'success',
            'message': 'Face verified successfully.',
            'subject': session.subject.name,
            'classroom': session.classroom.name,
            'distance_meters': distance,
            'accuracy_meters': accuracy,
            'time': now_local_time.strftime('%I:%M %p'),
        }
    )


# ==========================================
# 5. EXISTING PROFESSOR CAMERA & AI LOGIC
# ==========================================


@professor_required
@require_GET
def start_camera_attendance(request):
    """Render the HTML page where the webcam streams frames for recognition."""
    my_subjects = list(Subject.objects.filter(professor=request.user).order_by('id'))
    selected_subject = my_subjects[0] if my_subjects else _get_professor_subject(request.user)
    requested_id = request.GET.get('subject_id')
    if requested_id:
        for subj in my_subjects:
            if str(subj.id) == str(requested_id):
                selected_subject = subj
                break

    return render(
        request,
        'take_attendance.html',
        {
            'my_subjects': my_subjects,
            'selected_subject': selected_subject,
        },
    )


@professor_required
@require_POST
@rate_limit('attendance_frame', limit=120, window_seconds=60, key_by='user')
def process_attendance_frame(request):
    """Receive a single base64 frame from JS, recognize students, and mark Present."""
    try:
        img, data = _decode_base64_image(request)
    except ValueError as exc:
        return JsonResponse({'status': 'error', 'message': str(exc)}, status=400)

    try:
        from .face_utils import get_trained_recognizer, process_single_recognition_frame

        subject = _get_professor_subject(request.user, data.get('subject_id'))
        student_ids = process_single_recognition_frame(img)

        if student_ids:
            students_by_id = {
                u.id: u
                for u in User.objects.filter(
                    id__in=student_ids, userprofile__user_type='Student'
                )
            }
            recognized = []
            for sid in student_ids:
                student_user = students_by_id.get(sid)
                if student_user is None:
                    continue
                mark_attendance_logic(
                    student_user, request.user, 'Present', subject=subject, face_verified=True
                )
                name = student_user.get_full_name() or student_user.username
                recognized.append({'id': student_user.id, 'name': name})

            if recognized:
                names = ', '.join(item['name'] for item in recognized)
                return JsonResponse(
                    {
                        'status': 'success',
                        'recognized': recognized,
                        'message': f'Recognized: {names}',
                    }
                )

        if get_trained_recognizer() is None:
            return JsonResponse(
                {
                    'status': 'error',
                    'message': 'No trained AI model found. Capture student faces and retrain AI first.',
                }
            )

        return JsonResponse({'status': 'analyzing', 'message': 'Analyzing face...'})
    except Exception:
        return JsonResponse(
            {'status': 'error', 'message': 'Error processing camera frame.'}, status=500
        )


@professor_required
@require_POST
@rate_limit('finish_attendance', limit=60, window_seconds=60, key_by='user')
def finish_attendance(request):
    """Mark unseen students for the selected subject as Absent when camera session ends."""
    subject = _get_professor_subject(request.user, request.POST.get('subject_id'))
    today = timezone.localdate()
    now_dt = timezone.now()
    now_time = timezone.localtime(now_dt).time()
    all_student_ids = list(
        UserProfile.objects.filter(user_type='Student').values_list('user_id', flat=True)
    )
    existing_ids = set(
        Attendance.objects.filter(
            date=today,
            subject=subject,
            student_id__in=all_student_ids,
        ).values_list('student_id', flat=True)
    )
    to_create = [
        Attendance(
            student_id=sid,
            date=today,
            subject=subject,
            status='Absent',
            time=now_time,
            professor=request.user,
            marked_at=now_dt,
        )
        for sid in all_student_ids
        if sid not in existing_ids
    ]
    if to_create:
        Attendance.objects.bulk_create(to_create, ignore_conflicts=True)
    absent_count = len(to_create)

    messages.success(
        request,
        f'Attendance finalized for {subject.name}! Marked {absent_count} student(s) as Absent.',
    )
    return redirect(f"{reverse('dashboard')}?subject_id={subject.id}")


def mark_attendance_logic(
    student_or_id,
    professor_user: User,
    status: str = 'Present',
    subject: Subject | None = None,
    face_verified: bool = False,
) -> None:
    """Create or update today's attendance record for a student and subject."""
    if status not in ('Present', 'Absent'):
        return

    if isinstance(student_or_id, User):
        student_user = student_or_id
    else:
        student_user = User.objects.filter(
            id=student_or_id, userprofile__user_type='Student'
        ).first()
        if student_user is None:
            return

    target_subject = subject or _get_professor_subject(professor_user)
    now_dt = timezone.now()
    defaults = {
        'status': status,
        'time': timezone.localtime(now_dt).time(),
        'professor': professor_user,
        'marked_at': now_dt,
    }
    if face_verified:
        defaults['face_verified'] = True

    Attendance.objects.update_or_create(
        student=student_user,
        date=timezone.localdate(),
        subject=target_subject,
        defaults=defaults,
    )


@professor_required
@require_POST
@rate_limit('train_model', limit=5, window_seconds=300, key_by='user')
def train_attendance_model(request):
    """Train the LBPH model from Cloudinary samples and report actual status."""
    from .face_utils import train_model

    success, msg = train_model()
    if success:
        messages.success(request, msg)
    else:
        messages.error(request, msg)
    return redirect('dashboard')


@professor_required
@require_GET
def capture_face_samples(request, student_id):
    """Render the HTML page to capture a student's face samples for training."""
    student = get_object_or_404(User, id=student_id, userprofile__user_type='Student')
    return render(
        request,
        'capture_dataset.html',
        {
            'student_id': student.id,
            'student': student,
        },
    )


@professor_required
@require_POST
@rate_limit('capture_frame', limit=240, window_seconds=60, key_by='user')
def process_capture_frame(request, student_id):
    """Receive a single frame via JS, crop the face, and upload it to Cloudinary."""
    student = get_object_or_404(User, id=student_id, userprofile__user_type='Student')
    try:
        img, data = _decode_base64_image(request)
    except ValueError as exc:
        return JsonResponse({'status': 'error', 'message': str(exc)}, status=400)

    try:
        count = int(data.get('count', 1))
    except (TypeError, ValueError):
        return JsonResponse({'status': 'error', 'message': 'Invalid sample count.'}, status=400)

    if count < 1 or count > 50:
        return JsonResponse({'status': 'error', 'message': 'Sample count out of range.'}, status=400)

    try:
        from .face_utils import process_single_capture_frame

        success = process_single_capture_frame(img, student.id, count)
        if success:
            return JsonResponse({'status': 'success', 'message': f'Captured {count}/50'})
        return JsonResponse({'status': 'analyzing', 'message': 'No clear face detected...'})
    except Exception:
        return JsonResponse(
            {'status': 'error', 'message': 'Error saving face sample.'}, status=500
        )


# ==========================================
# 6. DASHBOARDS, RECORDS & EXCEL EXPORT
# ==========================================


@login_required
@require_GET
def dashboard_router(request):
    profile = _get_user_profile(request.user)
    if profile is None:
        return render(request, 'error.html', {'message': 'Profile not found.'}, status=403)
    if profile.user_type == 'Professor':
        return professor_dashboard(request)
    return student_dashboard(request)


@professor_required
@require_GET
def professor_dashboard(request):
    my_subjects = list(Subject.objects.filter(professor=request.user).order_by('id'))
    if not my_subjects:
        selected_subject = _get_professor_subject(request.user)
        my_subjects = [selected_subject]
    else:
        selected_subject = my_subjects[0]
        req_subj = request.GET.get('subject_id')
        if req_subj:
            for subj in my_subjects:
                if str(subj.id) == str(req_subj):
                    selected_subject = subj
                    break

    classrooms = list(Classroom.objects.filter(professor=request.user).order_by('name'))
    active_sessions = [
        s
        for s in AttendanceSession.objects.filter(
            professor=request.user, is_active=True
        )
        .select_related('subject', 'classroom')
        .order_by('-started_at')[:5]
        if s.is_valid_now()
    ]
    session_form = AttendanceSessionForm(
        professor=request.user,
        initial={
            'subject': selected_subject.id,
            'classroom': classrooms[0].id if classrooms else None,
        },
    )

    search_query = (request.GET.get('q') or '').strip()[:100]
    students_qs = (
        UserProfile.objects.filter(user_type='Student')
        .select_related('user')
        .only(
            'id',
            'roll_no',
            'user__id',
            'user__username',
            'user__first_name',
            'user__last_name',
        )
        .order_by('roll_no', 'user__username')
    )
    if search_query:
        total_students = students_qs.count()
        students_qs = students_qs.filter(
            Q(roll_no__icontains=search_query)
            | Q(user__username__icontains=search_query)
            | Q(user__first_name__icontains=search_query)
            | Q(user__last_name__icontains=search_query)
        )
        students_page = Paginator(students_qs, 25).get_page(request.GET.get('page'))
    else:
        students_page = Paginator(students_qs, 25).get_page(request.GET.get('page'))
        total_students = students_page.paginator.count

    today = timezone.localdate()
    today_qs = Attendance.objects.filter(date=today, subject=selected_subject)
    stats = today_qs.aggregate(
        present_count=Count('id', filter=Q(status='Present')),
        absent_count=Count('id', filter=Q(status='Absent')),
    )
    present_count = stats['present_count'] or 0
    absent_count = stats['absent_count'] or 0

    recent_logs = list(
        today_qs.select_related('student', 'subject', 'classroom')
        .only(
            'id',
            'time',
            'status',
            'face_verified',
            'location_verified',
            'distance_meters',
            'student__id',
            'student__username',
            'student__first_name',
            'student__last_name',
            'subject__id',
            'subject__name',
            'classroom__id',
            'classroom__name',
        )
        .order_by('-time')[:100]
    )

    avg_rate = (present_count / total_students * 100) if total_students > 0 else 0.0
    avg_rate = min(round(avg_rate, 1), 100.0)

    return render(
        request,
        'professor_dashboard.html',
        {
            'total_students': total_students,
            'present_count': present_count,
            'attendance_rate': avg_rate,
            'absentees': absent_count,
            'recent_logs': recent_logs,
            'students': students_page,
            'my_subjects': my_subjects,
            'selected_subject': selected_subject,
            'search_query': search_query,
            'classrooms': classrooms,
            'active_sessions': active_sessions,
            'session_form': session_form,
        },
    )


@student_required
@require_GET
def student_dashboard(request):
    today = timezone.localdate()
    all_records = Attendance.objects.filter(student=request.user)
    stats = all_records.aggregate(
        total=Count('id'),
        present=Count('id', filter=Q(status='Present')),
        absent=Count('id', filter=Q(status='Absent')),
    )
    total_lectures = stats['total'] or 0
    present_count = stats['present'] or 0
    absent_count = stats['absent'] or 0

    today_logs = list(
        all_records.filter(date=today)
        .select_related('subject', 'classroom')
        .only(
            'id',
            'date',
            'time',
            'status',
            'face_verified',
            'location_verified',
            'distance_meters',
            'subject__id',
            'subject__name',
            'classroom__id',
            'classroom__name',
        )
        .order_by('-time')
    )

    context = {
        'overall': round((present_count / total_lectures * 100), 1) if total_lectures > 0 else 0,
        'attended_display': f'{present_count}/{total_lectures}',
        'missed': absent_count,
        'logs': today_logs,
    }
    return render(request, 'student_dashboard.html', context)


@professor_required
@require_POST
@rate_limit('update_attendance', limit=60, window_seconds=60, key_by='user')
def update_attendance(request, student_id, status):
    if status not in ('Present', 'Absent'):
        messages.error(request, 'Invalid attendance status.')
        return redirect('dashboard')

    student_user = get_object_or_404(User, id=student_id, userprofile__user_type='Student')
    subject = _get_professor_subject(request.user, request.POST.get('subject_id'))
    mark_attendance_logic(student_user, request.user, status, subject=subject)
    return redirect(f"{reverse('dashboard')}?subject_id={subject.id}")


@login_required
@require_GET
def attendance_records(request):
    user_profile = _get_user_profile(request.user)
    if user_profile is None:
        return render(request, 'error.html', {'message': 'Profile not found.'}, status=403)

    is_professor = user_profile.user_type == 'Professor'
    if is_professor:
        logs_qs = (
            Attendance.objects.filter(
                Q(subject__professor=request.user)
                | Q(subject__isnull=True, professor=request.user)
            )
            .select_related('student', 'subject', 'classroom')
            .only(
                'id',
                'date',
                'time',
                'status',
                'face_verified',
                'location_verified',
                'distance_meters',
                'student__id',
                'student__username',
                'student__first_name',
                'student__last_name',
                'subject__id',
                'subject__name',
                'classroom__id',
                'classroom__name',
            )
            .order_by('-date', '-time')
        )
    else:
        logs_qs = (
            Attendance.objects.filter(student=request.user)
            .select_related('student', 'subject', 'classroom')
            .only(
                'id',
                'date',
                'time',
                'status',
                'face_verified',
                'location_verified',
                'distance_meters',
                'student__id',
                'student__username',
                'student__first_name',
                'student__last_name',
                'subject__id',
                'subject__name',
                'classroom__id',
                'classroom__name',
            )
            .order_by('-date', '-time')
        )

    logs_page = Paginator(logs_qs, 50).get_page(request.GET.get('page'))
    return render(
        request,
        'attendance_records.html',
        {
            'logs': logs_page,
            'is_professor': is_professor,
        },
    )


@professor_required
@require_GET
@rate_limit('export_excel', limit=20, window_seconds=60, key_by='user')
def export_attendance_excel(request):
    """Export professor's attendance records (with GPS & Face status) to an .xlsx workbook."""
    import xlsxwriter

    records_qs = (
        Attendance.objects.filter(
            Q(subject__professor=request.user)
            | Q(subject__isnull=True, professor=request.user)
        )
        .select_related('student', 'student__userprofile', 'subject', 'classroom', 'session')
        .order_by('-date', '-time')
    )
    subject_id = request.GET.get('subject_id')
    if subject_id:
        try:
            records_qs = records_qs.filter(subject_id=int(subject_id))
        except (TypeError, ValueError):
            pass

    session_id = request.GET.get('session_id')
    if session_id:
        try:
            records_qs = records_qs.filter(session_id=int(session_id))
        except (TypeError, ValueError):
            pass

    output = io.BytesIO()
    workbook = xlsxwriter.Workbook(
        output,
        {'in_memory': True, 'strings_to_formulas': False, 'strings_to_urls': False},
    )
    worksheet = workbook.add_worksheet('Attendance Report')

    header_fmt = workbook.add_format(
        {
            'bold': True,
            'bg_color': '#6D28D9',
            'font_color': '#FFFFFF',
            'border': 1,
        }
    )
    cell_fmt = workbook.add_format({'border': 1})

    headers = [
        'Student Name',
        'Roll No',
        'Department',
        'Subject',
        'Classroom',
        'Date',
        'Time (IST)',
        'Status',
        'Face Verified',
        'GPS Verified',
        'Distance (m)',
        'GPS Accuracy (m)',
    ]
    for col, title in enumerate(headers):
        worksheet.write(0, col, title, header_fmt)

    widths = [24, 14, 18, 20, 20, 14, 14, 12, 14, 14, 14, 16]
    for col, width in enumerate(widths):
        worksheet.set_column(col, col, width)

    for row_idx, rec in enumerate(records_qs[:5000], start=1):
        profile = _get_user_profile(rec.student)
        student_name = rec.student.get_full_name() or rec.student.username
        roll_no = profile.roll_no if profile and profile.roll_no else ''
        dept = profile.department if profile else ''
        subj_name = rec.subject.name if rec.subject else 'General'
        room_name = rec.classroom.name if rec.classroom else '-'
        date_str = rec.date.strftime('%Y-%m-%d') if rec.date else ''
        time_str = rec.time.strftime('%I:%M %p') if rec.time else ''

        values = [
            student_name,
            roll_no,
            dept,
            subj_name,
            room_name,
            date_str,
            time_str,
            rec.status,
            'Yes' if rec.face_verified else 'No',
            'Yes' if rec.location_verified else 'No',
            round(rec.distance_meters, 2) if rec.distance_meters is not None else '',
            round(rec.gps_accuracy_meters, 2) if rec.gps_accuracy_meters is not None else '',
        ]
        for col, val in enumerate(values):
            worksheet.write(row_idx, col, val, cell_fmt)

    workbook.close()
    output.seek(0)

    filename = f'surescan_attendance_{timezone.localdate().strftime("%Y%m%d")}.xlsx'
    response = HttpResponse(
        output.getvalue(),
        content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    )
    response['Content-Disposition'] = f'attachment; filename="{filename}"'
    return response


@professor_required
@require_POST
def submit_attendance(request):
    log_ids = [
        int(raw_id)
        for raw_id in request.POST.getlist('log_ids')
        if str(raw_id).strip().isdigit() and int(str(raw_id).strip()) > 0
    ]
    verified_count = (
        Attendance.objects.filter(
            id__in=log_ids,
            subject__professor=request.user,
        ).count()
        if log_ids
        else 0
    )

    if not verified_count:
        messages.warning(request, 'No valid attendance records to submit.')
        return redirect('dashboard')

    messages.success(request, f'Attendance for {verified_count} record(s) confirmed!')
    return redirect('attendance_records')
