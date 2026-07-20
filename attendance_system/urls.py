from django.urls import path
from django.contrib.auth import views as auth_views
from . import views

urlpatterns = [
    # 1. Login is now the Home Page (Empty path)
    path('', auth_views.LoginView.as_view(template_name='login.html'), name='login'),
    
    # 2. Registration
    path('register/', views.register_view, name='register'),
    
    # 3. Dashboard Router (Handles Professor vs Student logic)
    path('dashboard/', views.dashboard_router, name='dashboard'),
    
    # 4. Attendance Action (Flexible for both Present and Absent)
    # This replaces 'mark_present' and handles status as a string variable
    path('update-attendance/<int:student_id>/<str:status>/', views.update_attendance, name='update_attendance'),
    
    # ==========================================
    # 5. CAMERA & AI LOGIC (WEB-BASED ENDPOINTS)
    # ==========================================
    # Daily Attendance Scanning
    path('start-camera/', views.start_camera_attendance, name='start_camera'), # Renders the UI
    path('process-attendance-frame/', views.process_attendance_frame, name='process_attendance_frame'), # Receives JS frames
    path('finish-attendance/', views.finish_attendance, name='finish_attendance'), # Finalizes attendance
    
    # Dataset Collection
    path('capture-face/<int:student_id>/', views.capture_face_samples, name='capture_face_samples'), # Renders the UI
    path('process-capture-frame/<int:student_id>/', views.process_capture_frame, name='process_capture_frame'), # Receives JS frames
    
    # AI Training
    path('train-model/', views.train_attendance_model, name='train_model'),

    # ==========================================
    # 6. RECORDS & UTILS
    # ==========================================
    path('records/', views.attendance_records, name='attendance_records'),
    path('submit-attendance/', views.submit_attendance, name='submit_attendance'),

    # ==========================================
    # 7. LOGOUT FLOW
    # ==========================================
    # This shows the "Are you sure?" page
    path('logout-confirm/', views.logout_confirm_view, name='logout_confirm'), 
    
    # This actually performs the logout action
    path('logout/', views.custom_logout, name='logout'),
]