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

    # 5. Professor Classroom Location & QR Attendance Sessions
    path('classroom/settings/', views.classroom_settings, name='classroom_settings'),
    path('classroom/<int:classroom_id>/edit/', views.edit_classroom, name='edit_classroom'),
    path('session/start/', views.start_attendance_session, name='start_attendance_session'),
    path('session/<int:session_id>/qr/', views.session_qr_view, name='session_qr'),
    path('session/<int:session_id>/status/', views.session_live_status, name='session_live_status'),
    path('session/<int:session_id>/stop/', views.stop_attendance_session, name='stop_attendance_session'),

    # 6. Student QR + GPS + Face Verification Workflow
    path('student/mark-attendance/', views.student_mark_attendance, name='student_mark_attendance'),
    path('student/decode-qr/', views.student_decode_qr_frame, name='student_decode_qr'),
    path('student/validate-qr/', views.student_validate_qr, name='student_validate_qr'),
    path('student/verify-location/', views.student_verify_location, name='student_verify_location'),
    path('student/verify-face-mark/', views.student_verify_face_and_mark, name='student_verify_face_and_mark'),

    # 7. Existing Professor Camera & AI Logic (Web-based endpoints)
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

    # 8. Records, Excel Export & Utils
    path('records/', views.attendance_records, name='attendance_records'),
    path('records/export/', views.export_attendance_excel, name='export_attendance_excel'),
    path('submit-attendance/', views.submit_attendance, name='submit_attendance'),

    # 9. Logout Flow
    path('logout-confirm/', views.logout_confirm_view, name='logout_confirm'),
    path('logout/', views.custom_logout, name='logout'),
]
