import base64
import datetime
import io
import json
import os
import subprocess
import sys
import zipfile
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from django.conf import settings
from django.contrib.auth.models import User
from django.contrib.staticfiles import finders
from django.core.cache import cache
from django.db import connection
from django.http import HttpResponse
from django.test import RequestFactory, TestCase, override_settings
from django.test.utils import CaptureQueriesContext
from django.urls import reverse
from django.utils import timezone

from .face_utils import _fetch_cloud_model_meta, _get_model_paths
from .geo_utils import haversine_distance_meters, sign_location_proof, sign_session_qr_token
from .models import (
    Attendance,
    AttendanceSession,
    AttendanceVerificationLog,
    Classroom,
    Subject,
    UserProfile,
)
from .qr_utils import _encode_qr_matrix
from .security import SecurityHeadersMiddleware


def _make_base64_jpeg(width: int = 100, height: int = 100) -> str:
    img = np.full((height, width, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode('.jpg', img)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode('ascii')
    return f'data:image/jpeg;base64,{b64}'


@override_settings(RATE_LIMIT_ENABLED=False, SECURE_SSL_REDIRECT=False)
class AttendanceSystemTests(TestCase):
    def setUp(self):
        cache.clear()
        self.professor = User.objects.create_user(
            username='prof1',
            password='StrongPassword123!',
            first_name='Ada',
            last_name='Lovelace',
            email='ada@example.com',
        )
        UserProfile.objects.create(
            user=self.professor,
            user_type='Professor',
            department='CS',
        )
        self.subject = Subject.objects.create(name='AI 101', professor=self.professor)

        self.student1 = User.objects.create_user(
            username='stud1',
            password='StrongPassword123!',
            first_name='Alice',
            last_name='Smith',
            email='alice@example.com',
        )
        UserProfile.objects.create(
            user=self.student1,
            user_type='Student',
            roll_no='CS001',
            department='CS',
        )

        self.student2 = User.objects.create_user(
            username='stud2',
            password='StrongPassword123!',
            first_name='Bob',
            last_name='Jones',
            email='bob@example.com',
        )
        UserProfile.objects.create(
            user=self.student2,
            user_type='Student',
            roll_no='CS002',
            department='CS',
        )

    def test_student_registration_enforces_unique_roll_no_and_hashes_password(self):
        ok_resp = self.client.post(
            reverse('register'),
            {
                'username': 'stud3',
                'first_name': 'Charlie',
                'last_name': 'Brown',
                'email': 'charlie@example.com',
                'password': 'StrongPassword123!',
                'user_type': 'Student',
                'department': 'CS',
                'roll_no': 'CS003',
            },
        )
        self.assertRedirects(ok_resp, reverse('login'))
        created = User.objects.get(username='stud3')
        self.assertTrue(created.password.startswith('pbkdf2_sha256$'))

        dup_resp = self.client.post(
            reverse('register'),
            {
                'username': 'stud4',
                'first_name': 'Dan',
                'last_name': 'Brown',
                'email': 'dan@example.com',
                'password': 'StrongPassword123!',
                'user_type': 'Student',
                'department': 'CS',
                'roll_no': 'cs001',
            },
        )
        self.assertEqual(dup_resp.status_code, 200)
        self.assertFalse(User.objects.filter(username='stud4').exists())

    def test_weak_password_and_xss_input_rejected_on_registration(self):
        weak_resp = self.client.post(
            reverse('register'),
            {
                'username': 'weakstud',
                'first_name': '<script>alert(1)</script>',
                'last_name': 'Tester',
                'email': 'weak@example.com',
                'password': '123',
                'user_type': 'Student',
                'department': 'CS',
                'roll_no': 'CS099',
            },
        )
        self.assertEqual(weak_resp.status_code, 200)
        self.assertFalse(User.objects.filter(username='weakstud').exists())

    @override_settings(PROFESSOR_REGISTRATION_CODE='')
    def test_professor_self_registration_disabled_when_code_unset(self):
        resp = self.client.post(
            reverse('register'),
            {
                'username': 'prof_unauth',
                'first_name': 'Eve',
                'last_name': 'Hacker',
                'email': 'eve@example.com',
                'password': 'StrongPassword123!',
                'user_type': 'Professor',
                'department': 'CS',
                'subject_name': 'Security',
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(User.objects.filter(username='prof_unauth').exists())

    @override_settings(PROFESSOR_REGISTRATION_CODE='FACULTY-2026')
    def test_professor_registration_requires_code_when_configured(self):
        bad_resp = self.client.post(
            reverse('register'),
            {
                'username': 'prof_bad',
                'first_name': 'Bad',
                'last_name': 'Prof',
                'email': 'bad@example.com',
                'password': 'StrongPassword123!',
                'user_type': 'Professor',
                'department': 'CS',
                'subject_name': 'Systems',
                'professor_code': 'wrong',
            },
        )
        self.assertEqual(bad_resp.status_code, 200)
        self.assertFalse(User.objects.filter(username='prof_bad').exists())

        ok_resp = self.client.post(
            reverse('register'),
            {
                'username': 'prof_ok',
                'first_name': 'Grace',
                'last_name': 'Hopper',
                'email': 'grace@example.com',
                'password': 'StrongPassword123!',
                'user_type': 'Professor',
                'department': 'CS',
                'subject_name': 'Compilers',
                'professor_code': 'FACULTY-2026',
            },
        )
        self.assertRedirects(ok_resp, reverse('login'))
        self.assertTrue(
            Subject.objects.filter(name='Compilers', professor__username='prof_ok').exists()
        )

    def test_default_admin_route_hidden_and_custom_admin_present(self):
        default_resp = self.client.get('/admin/')
        self.assertEqual(default_resp.status_code, 404)

        custom_resp = self.client.get(f'/{settings.ADMIN_URL}', follow=False)
        self.assertEqual(custom_resp.status_code, 302)

    @override_settings(RATE_LIMIT_ENABLED=True)
    def test_login_rate_limiting_blocks_brute_force(self):
        cache.clear()
        for _ in range(5):
            resp = self.client.post(
                reverse('login'),
                {'username': 'stud1', 'password': 'WrongPassword!'},
            )
            self.assertEqual(resp.status_code, 200)

        blocked = self.client.post(
            reverse('login'),
            {'username': 'stud1', 'password': 'WrongPassword!'},
        )
        self.assertEqual(blocked.status_code, 429)

    def test_security_headers_and_no_cors_headers_on_responses(self):
        self.client.login(username='stud1', password='StrongPassword123!')
        resp = self.client.get(reverse('dashboard'))
        self.assertEqual(resp.status_code, 200)
        self.assertIn("frame-ancestors 'none'", resp['Content-Security-Policy'])
        self.assertEqual(resp['X-Content-Type-Options'], 'nosniff')
        self.assertEqual(resp['X-Frame-Options'], 'DENY')
        self.assertEqual(resp['Permissions-Policy'], 'camera=(self), microphone=(), geolocation=(self)')
        self.assertIn('no-store', resp['Cache-Control'])
        self.assertNotIn('Access-Control-Allow-Origin', resp)

    def test_user_without_profile_handled_gracefully(self):
        User.objects.create_user(username='admin_no_prof', password='StrongPassword123!')
        self.client.login(username='admin_no_prof', password='StrongPassword123!')

        for url in (
            reverse('dashboard'),
            reverse('attendance_records'),
            reverse('start_camera'),
        ):
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 403)

        api_resp = self.client.post(
            reverse('process_attendance_frame'),
            data=json.dumps({'image': _make_base64_jpeg()}),
            content_type='application/json',
        )
        self.assertEqual(api_resp.status_code, 403)

    def test_student_blocked_from_professor_endpoints(self):
        self.client.login(username='stud1', password='StrongPassword123!')

        resp = self.client.get(reverse('start_camera'))
        self.assertRedirects(resp, reverse('dashboard'))

        api_resp = self.client.post(
            reverse('process_attendance_frame'),
            data=json.dumps({'image': _make_base64_jpeg()}),
            content_type='application/json',
        )
        self.assertEqual(api_resp.status_code, 403)

    def test_state_changing_endpoints_require_post(self):
        self.client.login(username='prof1', password='StrongPassword123!')

        for url in (
            reverse('update_attendance', args=[self.student1.id, 'Present']),
            reverse('finish_attendance'),
            reverse('train_model'),
            reverse('logout'),
        ):
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 405, f'Expected 405 for GET {url}')

    def test_manual_update_and_finish_attendance(self):
        self.client.login(username='prof1', password='StrongPassword123!')

        resp = self.client.post(
            reverse('update_attendance', args=[self.student1.id, 'Present']),
            {'subject_id': self.subject.id},
        )
        self.assertRedirects(resp, f"{reverse('dashboard')}?subject_id={self.subject.id}")

        finish_resp = self.client.post(
            reverse('finish_attendance'),
            {'subject_id': self.subject.id},
        )
        self.assertRedirects(finish_resp, f"{reverse('dashboard')}?subject_id={self.subject.id}")

        today = timezone.localdate()
        self.assertEqual(
            Attendance.objects.get(student=self.student1, subject=self.subject, date=today).status,
            'Present',
        )
        self.assertEqual(
            Attendance.objects.get(student=self.student2, subject=self.subject, date=today).status,
            'Absent',
        )

    @patch('attendance_system.face_utils.process_single_recognition_frame')
    def test_process_attendance_frame_marks_multiple_students(self, mock_recognize):
        mock_recognize.return_value = [self.student1.id, self.student2.id]
        self.client.login(username='prof1', password='StrongPassword123!')

        resp = self.client.post(
            reverse('process_attendance_frame'),
            data=json.dumps({'image': _make_base64_jpeg(), 'subject_id': self.subject.id}),
            content_type='application/json',
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertEqual(payload['status'], 'success')
        self.assertEqual(len(payload['recognized']), 2)

        today = timezone.localdate()
        self.assertEqual(
            Attendance.objects.filter(subject=self.subject, date=today, status='Present').count(),
            2,
        )

    def test_process_attendance_frame_rejects_malformed_or_svg_image(self):
        self.client.login(username='prof1', password='StrongPassword123!')

        for bad_img in ('not-an-image', 'data:image/svg+xml;base64,PHN2Zz48L3N2Zz4='):
            resp = self.client.post(
                reverse('process_attendance_frame'),
                data=json.dumps({'image': bad_img}),
                content_type='application/json',
            )
            self.assertEqual(resp.status_code, 400)
            self.assertEqual(resp.json()['status'], 'error')

    def test_temp_model_paths_are_cross_platform(self):
        yml_path, gz_path = _get_model_paths()
        self.assertTrue(yml_path.endswith('face_track_trainer.yml'))
        self.assertTrue(gz_path.endswith('face_track_trainer.yml.gz'))

    def test_attendance_records_india_standard_time(self):
        self.assertEqual(settings.TIME_ZONE, 'Asia/Kolkata')

        # 20:00 UTC on Dec 7 == 01:30 AM IST (+05:30) on Dec 8
        utc_dt = datetime.datetime(2026, 12, 7, 20, 0, 0, tzinfo=datetime.timezone.utc)
        with patch('django.utils.timezone.now', return_value=utc_dt):
            record = Attendance.objects.create(
                student=self.student1,
                subject=self.subject,
                status='Present',
            )
        self.assertEqual(record.date, datetime.date(2026, 12, 8))
        self.assertEqual(record.time.hour, 1)
        self.assertEqual(record.time.minute, 30)

        # Verify 12-hour AM/PM rendering in records page (no "14:30 PM" bug)
        utc_afternoon = datetime.datetime(2026, 12, 7, 9, 5, 0, tzinfo=datetime.timezone.utc)
        with patch('django.utils.timezone.now', return_value=utc_afternoon):
            record2 = Attendance.objects.create(
                student=self.student2,
                subject=self.subject,
                status='Present',
            )
        self.assertEqual(record2.time.hour, 14)
        self.assertEqual(record2.time.minute, 35)

        self.client.login(username='prof1', password='StrongPassword123!')
        resp = self.client.get(reverse('attendance_records'))
        self.assertContains(resp, '02:35 PM')
        self.assertNotContains(resp, '14:35 PM')

    def test_login_and_dashboard_do_not_import_opencv_or_cloudinary(self):
        env = os.environ.copy()
        env['DJANGO_SECRET_KEY'] = 'subproc-test-secret-key-at-least-50-chars-long-123456'
        env['RATE_LIMIT_ENABLED'] = 'False'
        env.pop('VERCEL', None)
        code = (
            "import sys, os; "
            "os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'practice03.settings'); "
            "import django; django.setup(); "
            "from django.test import Client; "
            "c = Client(); r = c.get('/', HTTP_HOST='localhost', secure=True); "
            "assert r.status_code == 200, r.status_code; "
            "loaded = [m for m in ('cv2', 'numpy', 'cloudinary', 'attendance_system.face_utils') if m in sys.modules]; "
            "assert not loaded, f'Unexpected heavy imports: {loaded}'"
        )
        proc = subprocess.run(
            [sys.executable, '-c', code],
            cwd=str(settings.BASE_DIR),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_static_css_exists_and_not_marked_no_store(self):
        css_path = finders.find('css/app.css')
        self.assertIsNotNone(css_path)
        self.assertTrue(os.path.isfile(css_path))

        req = RequestFactory().get('/static/css/app.css')
        req.user = self.student1
        mw = SecurityHeadersMiddleware(lambda r: HttpResponse('body{}', content_type='text/css'))
        resp = mw(req)
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn('no-store', resp.get('Cache-Control', ''))

    def test_dashboard_query_counts_and_pagination(self):
        self.client.login(username='stud1', password='StrongPassword123!')
        with CaptureQueriesContext(connection) as stud_queries:
            stud_resp = self.client.get(reverse('dashboard'))
        self.assertEqual(stud_resp.status_code, 200)
        self.assertLessEqual(len(stud_queries), 5)

        self.client.login(username='prof1', password='StrongPassword123!')
        with CaptureQueriesContext(connection) as prof_queries:
            prof_resp = self.client.get(reverse('dashboard'))
        self.assertEqual(prof_resp.status_code, 200)
        self.assertLessEqual(len(prof_queries), 11)

        rec_resp = self.client.get(reverse('attendance_records'))
        self.assertEqual(rec_resp.status_code, 200)
        self.assertContains(rec_resp, 'Total Logs:')

    @patch('attendance_system.face_utils._ensure_cloudinary')
    def test_fetch_cloud_model_meta_uses_private_download_url(self, mock_ensure):
        mock_cloudinary = MagicMock()
        mock_cloudinary.utils.private_download_url.return_value = (
            'https://api.cloudinary.com/v1_1/demo/raw/download?sig=1'
        )
        mock_api = mock_cloudinary.api
        mock_api.resource.return_value = {
            'version': 12345,
            'secure_url': 'https://res.cloudinary.com/blocked',
        }
        mock_ensure.return_value = (mock_cloudinary, mock_api, None)

        url, version_tag, is_gz, public_id = _fetch_cloud_model_meta()
        self.assertEqual(url, 'https://api.cloudinary.com/v1_1/demo/raw/download?sig=1')
        self.assertEqual(version_tag, '12345')
        self.assertTrue(is_gz)
        self.assertEqual(public_id, 'trainer/trainer.yml.gz')
        mock_cloudinary.utils.private_download_url.assert_called_once_with(
            'trainer/trainer.yml.gz',
            '',
            resource_type='raw',
            type='upload',
        )

    def _create_classroom_and_session(self, expired: bool = False, active: bool = True):
        classroom, _ = Classroom.objects.get_or_create(
            professor=self.professor,
            name='Room CS-101',
            defaults={
                'latitude': '23.022505',
                'longitude': '72.571362',
                'allowed_radius_meters': 100,
                'max_gps_accuracy_meters': 100,
            },
        )
        now = timezone.now()
        expires_at = now - datetime.timedelta(minutes=5) if expired else now + datetime.timedelta(minutes=15)
        session = AttendanceSession.objects.create(
            professor=self.professor,
            subject=self.subject,
            classroom=classroom,
            is_active=active,
            started_at=now - datetime.timedelta(minutes=10),
            expires_at=expires_at,
        )
        return classroom, session

    def test_professor_classroom_settings_crud_and_idor_protection(self):
        self.client.login(username='prof1', password='StrongPassword123!')
        resp = self.client.post(
            reverse('classroom_settings'),
            {
                'name': 'Lab A',
                'latitude': '23.022505',
                'longitude': '72.571362',
                'allowed_radius_meters': 120,
                'max_gps_accuracy_meters': 80,
            },
        )
        self.assertRedirects(resp, reverse('classroom_settings'))
        room = Classroom.objects.get(professor=self.professor, name='Lab A')

        # Invalid latitude rejected
        bad_resp = self.client.post(
            reverse('classroom_settings'),
            {
                'name': 'Bad Room',
                'latitude': '95.000000',
                'longitude': '72.571362',
                'allowed_radius_meters': 100,
                'max_gps_accuracy_meters': 80,
            },
        )
        self.assertEqual(bad_resp.status_code, 200)
        self.assertFalse(Classroom.objects.filter(name='Bad Room').exists())

        # Another professor cannot edit this classroom
        prof2 = User.objects.create_user(username='prof2', password='StrongPassword123!')
        UserProfile.objects.create(user=prof2, user_type='Professor', department='IT')
        self.client.login(username='prof2', password='StrongPassword123!')
        self.assertEqual(self.client.get(reverse('edit_classroom', args=[room.id])).status_code, 404)

    def test_haversine_distance_calculation(self):
        self.assertAlmostEqual(
            haversine_distance_meters(23.022505, 72.571362, 23.022505, 72.571362),
            0.0,
            places=2,
        )
        dist = haversine_distance_meters(23.022505, 72.571362, 23.023505, 72.571362)
        self.assertTrue(105.0 <= dist <= 115.0)

    def test_qr_encode_and_opencv_decode_endpoint(self):
        _, session = self._create_classroom_and_session()
        token = sign_session_qr_token(session)
        qr_url = f'https://faceattends.vercel.app/student/mark-attendance/?token={token}'

        matrix = _encode_qr_matrix(qr_url)
        scale, q, n = 6, 4, len(matrix)
        img = np.full(((n + 2 * q) * scale, (n + 2 * q) * scale, 3), 255, dtype=np.uint8)
        for r in range(n):
            for c in range(n):
                if matrix[r][c]:
                    y0, x0 = (r + q) * scale, (c + q) * scale
                    img[y0:y0 + scale, x0:x0 + scale] = 0
        ok, buf = cv2.imencode('.png', img)
        self.assertTrue(ok)
        b64_png = 'data:image/png;base64,' + base64.b64encode(buf.tobytes()).decode('ascii')

        self.client.login(username='stud1', password='StrongPassword123!')
        resp = self.client.post(
            reverse('student_decode_qr'),
            data=json.dumps({'image': b64_png}),
            content_type='application/json',
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()['token'], qr_url)

    def test_student_qr_and_gps_validation_rejects_expired_outside_and_low_accuracy(self):
        _, expired_sess = self._create_classroom_and_session(expired=True)
        expired_token = sign_session_qr_token(expired_sess)

        self.client.login(username='stud1', password='StrongPassword123!')

        # Expired QR rejected
        exp_resp = self.client.post(
            reverse('student_validate_qr'),
            data=json.dumps({'token': expired_token}),
            content_type='application/json',
        )
        self.assertEqual(exp_resp.status_code, 400)
        self.assertIn('expired', exp_resp.json()['message'].lower())

        # Active session setup
        _, active_sess = self._create_classroom_and_session(expired=False, active=True)
        active_token = sign_session_qr_token(active_sess)

        # Outside classroom radius (~550m away)
        outside_resp = self.client.post(
            reverse('student_verify_location'),
            data=json.dumps(
                {
                    'token': active_token,
                    'latitude': 23.027505,
                    'longitude': 72.571362,
                    'accuracy': 20,
                }
            ),
            content_type='application/json',
        )
        self.assertEqual(outside_resp.status_code, 400)
        self.assertEqual(
            outside_resp.json()['message'],
            'You are outside the classroom attendance area.',
        )

        # Insufficient GPS accuracy (250m > 100m threshold)
        acc_resp = self.client.post(
            reverse('student_verify_location'),
            data=json.dumps(
                {
                    'token': active_token,
                    'latitude': 23.022550,
                    'longitude': 72.571380,
                    'accuracy': 250,
                }
            ),
            content_type='application/json',
        )
        self.assertEqual(acc_resp.status_code, 400)
        self.assertEqual(acc_resp.json()['message'], 'GPS accuracy is insufficient.')
        self.assertTrue(
            AttendanceVerificationLog.objects.filter(
                student=self.student1, session=active_sess, outcome='failed'
            ).exists()
        )

    @patch('attendance_system.face_utils.verify_student_face_in_frame')
    def test_student_full_gps_qr_face_attendance_flow_and_failures(self, mock_face_verify):
        classroom, session = self._create_classroom_and_session()
        token = sign_session_qr_token(session)

        self.client.login(username='stud1', password='StrongPassword123!')

        # Step 1: Valid QR
        qr_resp = self.client.post(
            reverse('student_validate_qr'),
            data=json.dumps({'token': token}),
            content_type='application/json',
        )
        self.assertEqual(qr_resp.status_code, 200)

        # Step 2: Valid GPS within ~15m
        gps_resp = self.client.post(
            reverse('student_verify_location'),
            data=json.dumps(
                {
                    'token': token,
                    'latitude': 23.022600,
                    'longitude': 72.571400,
                    'accuracy': 25,
                }
            ),
            content_type='application/json',
        )
        self.assertEqual(gps_resp.status_code, 200)
        proof = gps_resp.json()['location_proof']

        # Security check: student2 cannot use student1's location_proof
        self.client.login(username='stud2', password='StrongPassword123!')
        mock_face_verify.return_value = 'matched'
        spoof_resp = self.client.post(
            reverse('student_verify_face_and_mark'),
            data=json.dumps(
                {
                    'token': token,
                    'location_proof': proof,
                    'image': _make_base64_jpeg(),
                }
            ),
            content_type='application/json',
        )
        self.assertEqual(spoof_resp.status_code, 400)
        self.assertFalse(
            Attendance.objects.filter(student=self.student2, session=session).exists()
        )

        # Back to student1: face mismatch rejects attendance
        self.client.login(username='stud1', password='StrongPassword123!')
        mock_face_verify.return_value = 'mismatch'
        mismatch_resp = self.client.post(
            reverse('student_verify_face_and_mark'),
            data=json.dumps(
                {
                    'token': token,
                    'location_proof': proof,
                    'image': _make_base64_jpeg(),
                }
            ),
            content_type='application/json',
        )
        self.assertEqual(mismatch_resp.status_code, 400)
        self.assertEqual(mismatch_resp.json()['message'], 'Face verification failed.')
        self.assertFalse(
            Attendance.objects.filter(student=self.student1, session=session).exists()
        )

        # Face matches -> marks Present with full GPS & Face audit data
        mock_face_verify.return_value = 'matched'
        ok_resp = self.client.post(
            reverse('student_verify_face_and_mark'),
            data=json.dumps(
                {
                    'token': token,
                    'location_proof': proof,
                    'image': _make_base64_jpeg(),
                }
            ),
            content_type='application/json',
        )
        self.assertEqual(ok_resp.status_code, 200)
        self.assertEqual(ok_resp.json()['message'], 'Face verified successfully.')

        att = Attendance.objects.get(student=self.student1, session=session)
        self.assertEqual(att.status, 'Present')
        self.assertTrue(att.face_verified)
        self.assertTrue(att.location_verified)
        self.assertEqual(att.classroom, classroom)
        self.assertEqual(att.professor, self.professor)
        self.assertIsNotNone(att.distance_meters)
        self.assertLessEqual(att.distance_meters, 100.0)

        # Duplicate mark attempt rejected with 409
        dup_resp = self.client.post(
            reverse('student_verify_face_and_mark'),
            data=json.dumps(
                {
                    'token': token,
                    'location_proof': proof,
                    'image': _make_base64_jpeg(),
                }
            ),
            content_type='application/json',
        )
        self.assertEqual(dup_resp.status_code, 409)
        self.assertEqual(dup_resp.json()['message'], 'Attendance already marked.')

    def test_professor_excel_export_and_session_qr_flow(self):
        classroom, session = self._create_classroom_and_session()
        Attendance.objects.create(
            student=self.student1,
            subject=self.subject,
            professor=self.professor,
            classroom=classroom,
            session=session,
            status='Present',
            face_verified=True,
            location_verified=True,
            distance_meters=12.4,
            gps_accuracy_meters=18.0,
        )

        # Student blocked from Excel export
        self.client.login(username='stud1', password='StrongPassword123!')
        self.assertEqual(
            self.client.get(reverse('export_attendance_excel')).status_code,
            302,
        )

        # Professor gets valid XLSX workbook
        self.client.login(username='prof1', password='StrongPassword123!')
        qr_page = self.client.get(reverse('session_qr', args=[session.id]))
        self.assertEqual(qr_page.status_code, 200)
        self.assertContains(qr_page, '<svg')

        export_resp = self.client.get(reverse('export_attendance_excel'))
        self.assertEqual(export_resp.status_code, 200)
        self.assertEqual(
            export_resp['Content-Type'],
            'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        )
        self.assertTrue(export_resp.content.startswith(b'PK'))

    def test_professor_dashboard_renders_subject_switcher_with_multiple_subjects(self):
        Subject.objects.create(name='Databases 202', professor=self.professor)
        self.client.login(username='prof1', password='StrongPassword123!')
        resp = self.client.get(reverse('dashboard'))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'id="subjectSelect"')
        self.assertContains(resp, 'Databases 202')

    @override_settings(RATE_LIMIT_ENABLED=True)
    def test_register_rate_limit_applies_only_to_post_requests(self):
        cache.clear()
        # Multiple page refreshes (GET) must not trigger registration rate limit
        for _ in range(8):
            get_resp = self.client.get(reverse('register'))
            self.assertEqual(get_resp.status_code, 200)

        # Repeated invalid POST attempts hit 429 on 6th attempt
        for _ in range(5):
            post_resp = self.client.post(reverse('register'), {'username': 'bad'})
            self.assertEqual(post_resp.status_code, 200)

        blocked_resp = self.client.post(reverse('register'), {'username': 'bad'})
        self.assertEqual(blocked_resp.status_code, 429)

    def test_stop_session_marks_only_unseen_students_absent_in_bulk(self):
        classroom, session = self._create_classroom_and_session()
        Attendance.objects.create(
            student=self.student1,
            subject=self.subject,
            professor=self.professor,
            classroom=classroom,
            session=session,
            status='Present',
            face_verified=True,
            location_verified=True,
        )

        self.client.login(username='prof1', password='StrongPassword123!')
        resp = self.client.post(
            reverse('stop_attendance_session', args=[session.id]),
            {'mark_absent': '1'},
        )
        self.assertRedirects(resp, f"{reverse('dashboard')}?subject_id={self.subject.id}")

        session.refresh_from_db()
        self.assertFalse(session.is_active)
        today = timezone.localdate()
        self.assertEqual(
            Attendance.objects.get(student=self.student1, subject=self.subject, date=today).status,
            'Present',
        )
        self.assertEqual(
            Attendance.objects.get(student=self.student2, subject=self.subject, date=today).status,
            'Absent',
        )

    def test_excel_export_disables_formula_interpretation(self):
        classroom, session = self._create_classroom_and_session()
        profile1 = self.student1.userprofile
        profile1.department = '=1+1'
        profile1.save(update_fields=['department'])

        Attendance.objects.create(
            student=self.student1,
            subject=self.subject,
            professor=self.professor,
            classroom=classroom,
            session=session,
            status='Present',
        )
        self.client.login(username='prof1', password='StrongPassword123!')
        resp = self.client.get(reverse('export_attendance_excel'))
        self.assertEqual(resp.status_code, 200)

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            sheet_xml = zf.read('xl/worksheets/sheet1.xml').decode('utf-8')
        self.assertNotIn('<f>', sheet_xml)

    def test_location_proof_preserves_exact_boundary_precision(self):
        classroom, session = self._create_classroom_and_session()
        proof = sign_location_proof(
            self.student1.id,
            session.id,
            23.0225054,
            72.5713624,
            0.05,
            15.125,
        )
        from .geo_utils import verify_location_proof

        parsed = verify_location_proof(proof, self.student1.id, session.id)
        self.assertIsNotNone(parsed)
        self.assertAlmostEqual(parsed['lat'], 23.0225054, places=7)
        self.assertAlmostEqual(parsed['lon'], 72.5713624, places=7)
        self.assertAlmostEqual(parsed['acc'], 15.125, places=3)

    def test_qr_encoder_versions_1_through_10_decode_with_opencv(self):
        detector = cv2.QRCodeDetector()
        for length in (12, 34, 80, 136, 194, 260):
            payload = 'Q' * length
            matrix = _encode_qr_matrix(payload)
            scale, q, n = 4, 4, len(matrix)
            img = np.full(((n + 2 * q) * scale, (n + 2 * q) * scale, 3), 255, dtype=np.uint8)
            for r in range(n):
                for c in range(n):
                    if matrix[r][c]:
                        y0, x0 = (r + q) * scale, (c + q) * scale
                        img[y0:y0 + scale, x0:x0 + scale] = 0
            decoded, _, _ = detector.detectAndDecode(img)
            self.assertEqual(decoded, payload)

    def test_submit_attendance_rejects_malformed_log_ids_without_500(self):
        self.client.login(username='prof1', password='StrongPassword123!')
        resp = self.client.post(
            reverse('submit_attendance'),
            {'log_ids': ['not-an-int', '-5', '0', 'abc']},
        )
        self.assertRedirects(resp, reverse('dashboard'))

    @override_settings(RATE_LIMIT_ENABLED=True)
    def test_login_per_ip_rate_limit_blocks_password_spraying(self):
        cache.clear()
        for idx in range(25):
            resp = self.client.post(
                reverse('login'),
                {'username': f'spray_user_{idx}', 'password': 'WrongPassword!'},
            )
            self.assertEqual(resp.status_code, 200)

        blocked = self.client.post(
            reverse('login'),
            {'username': 'spray_user_25', 'password': 'WrongPassword!'},
        )
        self.assertEqual(blocked.status_code, 429)

    @patch('attendance_system.face_utils.urllib.request.urlopen')
    @patch('attendance_system.face_utils._is_cloudinary_configured', return_value=True)
    @patch('attendance_system.face_utils._ensure_cloudinary')
    def test_cloudinary_ssrf_url_validation_and_sanitized_train_error(
        self, mock_ensure, _mock_cfg, mock_urlopen
    ):
        from .face_utils import _download_dataset_sample, _validate_cloudinary_url, train_model

        for bad_url in (
            'http://res.cloudinary.com/demo/image/upload/sample.jpg',
            'https://169.254.169.254/latest/meta-data/',
            'file:///etc/passwd',
            'https://evil.example.com/a.jpg',
        ):
            with self.assertRaises(ValueError):
                _validate_cloudinary_url(bad_url)
            res = _download_dataset_sample({'public_id': 'dataset/10/1', 'secure_url': bad_url})
            self.assertIsNone(res)
        mock_urlopen.assert_not_called()

        mock_api = MagicMock()
        mock_api.resources.side_effect = RuntimeError('secret internal endpoint https://secret-host/leak')
        mock_ensure.return_value = (MagicMock(), mock_api, MagicMock())
        ok, msg = train_model()
        self.assertFalse(ok)
        self.assertEqual(msg, 'Could not reach Cloudinary dataset. Check configuration and network.')
        self.assertNotIn('secret-host', msg)
