import base64
import datetime
import json
import os
import subprocess
import sys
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
from .models import Attendance, Subject, UserProfile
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
        self.assertEqual(resp['Permissions-Policy'], 'camera=(self), microphone=(), geolocation=()')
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
        self.assertLessEqual(len(prof_queries), 8)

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
