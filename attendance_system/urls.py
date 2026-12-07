from django.urls import path

from . import views

urlpatterns = [
    # 1. Login (Home Page + /login/ alias, rate-limited)
    path('', views.SecureLoginView.as_view(), name='login'),
    path('login/', views.SecureLoginView.as_view(), name='login_alias'),

    # 2. Registration
    path('register/', views.register_view, name='register'),

    # 3. Dashboard Router (Handles Professor vs Student logic)
    path('dashboard/', views.dashboard_router, name='dashboard'),

    # 4. Attendance Action (POST-only)
    path(
        'update-attendance/<int:student_id>/<str:status>/',
        views.update_attendance,
        name='update_attendance',
    ),

    # 5. Camera & AI Logic (Web-based endpoints)
    path('start-camera/', views.start_camera_attendance, name='start_camera'),
    path(
        'process-attendance-frame/',
        views.process_attendance_frame,
        name='process_attendance_frame',
    ),
    path('finish-attendance/', views.finish_attendance, name='finish_attendance'),

    # Dataset Collection
    path(
        'capture-face/<int:student_id>/',
        views.capture_face_samples,
        name='capture_face_samples',
    ),
    path(
        'process-capture-frame/<int:student_id>/',
        views.process_capture_frame,
        name='process_capture_frame',
    ),

    # AI Training (POST-only)
    path('train-model/', views.train_attendance_model, name='train_model'),

    # 6. Records & Utils
    path('records/', views.attendance_records, name='attendance_records'),
    path('submit-attendance/', views.submit_attendance, name='submit_attendance'),

    # 7. Logout Flow
    path('logout-confirm/', views.logout_confirm_view, name='logout_confirm'),
    path('logout/', views.custom_logout, name='logout'),
]
