import json
import base64
import numpy as np
import cv2
import datetime

from django.http import JsonResponse
from django.contrib import messages
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib.auth import login, logout
from django.contrib.auth.models import User
from .models import Attendance, UserProfile, Subject
from .forms import RegistrationForm

# Note: We will need to update your face_utils.py next to define these new single-frame functions
from .face_utils import train_model, process_single_recognition_frame, process_single_capture_frame

# ==========================================
# 1. AUTHENTICATION & LOGOUT
# ==========================================

def custom_logout(request):
    """
    Standard logout that clears the session and redirects to login 
    WITHOUT error messages.
    """
    logout(request)
    return redirect('login')

def logout_confirm_view(request):
    """
    Optional confirmation page before logging out.
    """
    if request.method == 'POST':
        logout(request)
        return redirect('login')
    return render(request, 'logout_confirm.html')


def register_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        form = RegistrationForm(request.POST)
        if form.is_valid():
            form.save()
            return redirect('login')
    else:
        form = RegistrationForm()
    return render(request, 'register.html', {'form': form})

# ==========================================
# 2. CAMERA & AI LOGIC (WEB-BASED)
# ==========================================

@login_required
def start_camera_attendance(request):
    """Renders the HTML page where the webcam will open via JavaScript."""
    if request.user.userprofile.user_type == 'Professor':
        return render(request, 'take_attendance.html')
    return redirect('dashboard')

@login_required
def process_attendance_frame(request):
    """Receives a single base64 image frame from JS, processes it, and marks Present."""
    if request.method == 'POST' and request.user.userprofile.user_type == 'Professor':
        try:
            data = json.loads(request.body)
            image_data = data.get('image')
            
            if image_data:
                # Strip the "data:image/jpeg;base64," header
                format, imgstr = image_data.split(';base64,') 
                img_bytes = base64.b64decode(imgstr)
                img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)

                # Process the frame to find a face (Function to be written in face_utils)
                student_id = process_single_recognition_frame(img)
                
                if student_id:
                    # Face recognized! Mark them present.
                    mark_attendance_logic(student_id, request.user, 'Present')
                    
                    student_user = User.objects.get(id=student_id)
                    name = student_user.get_full_name() or student_user.username
                    return JsonResponse({'status': 'success', 'message': f'Recognized: {name}'})
                else:
                    return JsonResponse({'status': 'analyzing', 'message': 'Analyzing face...'})
                    
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)})
            
    return JsonResponse({'status': 'error', 'message': 'Invalid request'})

@login_required
def finish_attendance(request):
    """Called when the professor stops the camera to mark unseen students as Absent."""
    if request.user.userprofile.user_type == 'Professor':
        subject = Subject.objects.filter(professor=request.user).first()
        all_students = UserProfile.objects.filter(user_type='Student')
        today = datetime.date.today()
        absent_count = 0
        
        for profile in all_students:
            # If no attendance record exists for today, mark them Absent
            record, created = Attendance.objects.get_or_create(
                student=profile.user,
                date=today,
                subject=subject,
                defaults={'status': 'Absent', 'time': datetime.datetime.now().time()}
            )
            if created:
                absent_count += 1

        messages.success(request, f"Attendance finalized! Marked {absent_count} students as Absent.")
    return redirect('dashboard')


def mark_attendance_logic(student_id, professor_user, status='Present'):
    try:
        student_user = User.objects.get(id=student_id)
        subject = Subject.objects.filter(professor=professor_user).first()
        Attendance.objects.update_or_create(
            student=student_user,
            date=datetime.date.today(),
            subject=subject,
            defaults={'status': status, 'time': datetime.datetime.now().time()}
        )
    except Exception as e:
        print(f"Error marking attendance: {e}")

@login_required
def train_attendance_model(request):
    if request.user.userprofile.user_type == 'Professor':
        train_model()
        messages.success(request, "AI Model trained successfully.")
    return redirect('dashboard')

@login_required
def capture_face_samples(request, student_id):
    """Renders the HTML page to capture a student's face for training."""
    if request.user.userprofile.user_type == 'Professor':
        return render(request, 'capture_dataset.html', {'student_id': student_id})
    return redirect('dashboard')

@login_required
def process_capture_frame(request, student_id):
    """Receives a single frame via JS and uploads it to Cloudinary."""
    if request.method == 'POST' and request.user.userprofile.user_type == 'Professor':
        try:
            data = json.loads(request.body)
            image_data = data.get('image')
            count = data.get('count', 0)
            
            if image_data:
                format, imgstr = image_data.split(';base64,') 
                img_bytes = base64.b64decode(imgstr)
                img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)

                # Process the frame to crop the face and upload to Cloudinary (Function to be written)
                success = process_single_capture_frame(img, student_id, count)
                
                if success:
                    return JsonResponse({'status': 'success', 'message': f'Captured {count}/50'})
                else:
                    return JsonResponse({'status': 'analyzing', 'message': 'No clear face detected...'})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)})
            
    return JsonResponse({'status': 'error', 'message': 'Invalid request'})

# ==========================================
# 3. DASHBOARDS & RECORDS
# ==========================================

@login_required
def dashboard_router(request):
    try:
        profile = request.user.userprofile
        if profile.user_type == 'Professor':
            return professor_dashboard(request)
        return student_dashboard(request)
    except UserProfile.DoesNotExist:
        return render(request, 'error.html', {'message': 'Profile not found.'})

@login_required
def professor_dashboard(request):
    if request.user.userprofile.user_type != 'Professor':
        return redirect('dashboard')

    my_subjects = Subject.objects.filter(professor=request.user)
    students_list = UserProfile.objects.filter(user_type='Student').select_related('user')
    total_students = students_list.count()
    
    today = datetime.date.today()
    logs = Attendance.objects.filter(date=today, subject__in=my_subjects)
    
    present_count = logs.filter(status='Present').count()
    absent_count = logs.filter(status='Absent').count() 
    
    avg_rate = (present_count / total_students * 100) if total_students > 0 else 0

    return render(request, 'professor_dashboard.html', {
        'total_students': total_students,
        'attendance_rate': round(avg_rate, 1),
        'absentees': absent_count,
        'recent_logs': logs.order_by('-time'),
        'students': students_list,
        'my_subjects': my_subjects
    })

@login_required
def student_dashboard(request):
    today = datetime.date.today()
    all_records = Attendance.objects.filter(student=request.user)
    
    total_lectures = all_records.count()
    present_count = all_records.filter(status='Present').count()
    absent_count = all_records.filter(status='Absent').count()
    
    today_logs = all_records.filter(date=today).order_by('-time')
    
    context = {
        'overall': round((present_count / total_lectures * 100), 1) if total_lectures > 0 else 0,
        'attended_display': f"{present_count}/{total_lectures}",
        'missed': absent_count,
        'logs': today_logs,
    }
    return render(request, 'student_dashboard.html', context)

@login_required
def update_attendance(request, student_id, status):
    if request.user.userprofile.user_type == 'Professor':
        student_user = get_object_or_404(User, id=student_id)
        subject = Subject.objects.filter(professor=request.user).first()
        
        if not subject:
            subject, _ = Subject.objects.get_or_create(name="General", professor=request.user)

        Attendance.objects.update_or_create(
            student=student_user,
            date=datetime.date.today(),
            subject=subject,
            defaults={'status': status, 'time': datetime.datetime.now().time()}
        )
    return redirect('dashboard')

@login_required
def attendance_records(request):
    user_profile = request.user.userprofile
    if user_profile.user_type == 'Professor':
        my_subjects = Subject.objects.filter(professor=request.user)
        logs = Attendance.objects.filter(subject__in=my_subjects).order_by('-date', '-time')
    else:
        logs = Attendance.objects.filter(student=request.user).order_by('-date', '-time')
    return render(request, 'attendance_records.html', {'logs': logs})

@login_required
def submit_attendance(request):
    if request.method == 'POST':
        log_ids = request.POST.getlist('log_ids')
        if not log_ids:
            messages.warning(request, "No records to submit.")
            return redirect('dashboard')
        messages.success(request, f"Attendance for {len(log_ids)} students submitted!")
        return redirect('attendance_records')
    return redirect('dashboard')

