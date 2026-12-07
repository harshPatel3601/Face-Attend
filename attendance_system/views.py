import base64
from functools import wraps
import json

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import logout
from django.contrib.auth import views as auth_views
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.core.paginator import Paginator
from django.db.models import Count, Q
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_GET, require_POST

from .forms import RegistrationForm
from .models import Attendance, Subject, UserProfile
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


def professor_required(view_func):
    """Ensure the authenticated user has a Professor UserProfile."""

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

        if profile.user_type != 'Professor':
            if _is_json_request(request):
                return JsonResponse(
                    {'status': 'error', 'message': 'Professor access required.'}, status=403
                )
            return redirect('dashboard')

        return view_func(request, *args, **kwargs)

    return _wrapped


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


def _decode_base64_image(request):
    """Validate payload size/MIME and lazily decode a base64 data-URI image via OpenCV."""
    if len(request.body) > MAX_JSON_BODY_BYTES:
        raise ValueError('Payload exceeds maximum allowed size.')

    try:
        data = json.loads(request.body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError('Invalid JSON payload.') from exc

    if not isinstance(data, dict):
        raise ValueError('Invalid JSON object.')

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

        limited, _ = check_rate_limit('login', identifier, limit=5, window_seconds=300)
        if limited:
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


@rate_limit('register', limit=5, window_seconds=600, key_by='ip')
def register_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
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
# 2. CAMERA & AI LOGIC (WEB-BASED)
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
                mark_attendance_logic(student_user, request.user, 'Present', subject=subject)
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
    all_students = UserProfile.objects.filter(user_type='Student').select_related('user')
    today = timezone.localdate()
    now_time = timezone.localtime().time()
    absent_count = 0

    for profile in all_students:
        _, created = Attendance.objects.get_or_create(
            student=profile.user,
            date=today,
            subject=subject,
            defaults={'status': 'Absent', 'time': now_time},
        )
        if created:
            absent_count += 1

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
    Attendance.objects.update_or_create(
        student=student_user,
        date=timezone.localdate(),
        subject=target_subject,
        defaults={'status': status, 'time': timezone.localtime().time()},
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
@rate_limit('capture_frame', limit=120, window_seconds=60, key_by='user')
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
# 3. DASHBOARDS & RECORDS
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

    search_query = (request.GET.get('q') or '').strip()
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
        today_qs.select_related('student', 'subject')
        .only(
            'id',
            'time',
            'status',
            'student__id',
            'student__username',
            'student__first_name',
            'student__last_name',
            'subject__id',
            'subject__name',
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
            'attendance_rate': avg_rate,
            'absentees': absent_count,
            'recent_logs': recent_logs,
            'students': students_page,
            'my_subjects': my_subjects,
            'selected_subject': selected_subject,
            'search_query': search_query,
        },
    )


@login_required
@require_GET
def student_dashboard(request):
    profile = _get_user_profile(request.user)
    if profile is None:
        return render(request, 'error.html', {'message': 'Profile not found.'}, status=403)
    if profile.user_type != 'Student':
        return redirect('dashboard')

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
        .select_related('subject')
        .only('id', 'date', 'time', 'status', 'subject__id', 'subject__name')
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

    if user_profile.user_type == 'Professor':
        logs_qs = (
            Attendance.objects.filter(subject__professor=request.user)
            .select_related('student', 'subject')
            .only(
                'id',
                'date',
                'time',
                'status',
                'student__id',
                'student__username',
                'student__first_name',
                'student__last_name',
                'subject__id',
                'subject__name',
            )
            .order_by('-date', '-time')
        )
    else:
        logs_qs = (
            Attendance.objects.filter(student=request.user)
            .select_related('student', 'subject')
            .only(
                'id',
                'date',
                'time',
                'status',
                'student__id',
                'student__username',
                'student__first_name',
                'student__last_name',
                'subject__id',
                'subject__name',
            )
            .order_by('-date', '-time')
        )

    logs_page = Paginator(logs_qs, 50).get_page(request.GET.get('page'))
    return render(request, 'attendance_records.html', {'logs': logs_page})


@professor_required
@require_POST
def submit_attendance(request):
    log_ids = request.POST.getlist('log_ids')
    verified_count = Attendance.objects.filter(
        id__in=log_ids,
        subject__professor=request.user,
    ).count()

    if not verified_count:
        messages.warning(request, 'No valid attendance records to submit.')
        return redirect('dashboard')

    messages.success(request, f'Attendance for {verified_count} record(s) confirmed!')
    return redirect('attendance_records')
