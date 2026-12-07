import uuid

from django.contrib.auth.models import User
from django.db import models
from django.utils import timezone


def current_local_time():
    """Return the current time in the configured TIME_ZONE (Asia/Kolkata)."""
    return timezone.localtime().time()


class UserProfile(models.Model):
    USER_TYPES = (('Student', 'Student'), ('Professor', 'Professor'))
    user = models.OneToOneField(User, on_delete=models.CASCADE)
    user_type = models.CharField(max_length=10, choices=USER_TYPES, db_index=True)

    # Updated: roll_no is often what your AI script uses as the 'ID'
    roll_no = models.CharField(max_length=20, blank=True, null=True)
    department = models.CharField(max_length=100)

    def __str__(self):
        return f"{self.user.username} ({self.user_type})"


class Subject(models.Model):
    name = models.CharField(max_length=100)
    professor = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        limit_choices_to={'userprofile__user_type': 'Professor'},
    )

    def __str__(self):
        return self.name


class Classroom(models.Model):
    """Registered classroom GPS geofence managed by a professor."""

    professor = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name='classrooms',
        limit_choices_to={'userprofile__user_type': 'Professor'},
    )
    name = models.CharField(max_length=120)
    latitude = models.DecimalField(max_digits=9, decimal_places=6)
    longitude = models.DecimalField(max_digits=9, decimal_places=6)
    allowed_radius_meters = models.PositiveIntegerField(default=100)
    max_gps_accuracy_meters = models.PositiveIntegerField(default=100)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['name', '-updated_at']
        unique_together = ('professor', 'name')

    def __str__(self):
        return f'{self.name} ({self.latitude}, {self.longitude} ±{self.allowed_radius_meters}m)'


class AttendanceSession(models.Model):
    """Time-bound QR + GPS attendance session started by a professor."""

    professor = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name='attendance_sessions',
        limit_choices_to={'userprofile__user_type': 'Professor'},
    )
    subject = models.ForeignKey(
        Subject,
        on_delete=models.CASCADE,
        related_name='attendance_sessions',
    )
    classroom = models.ForeignKey(
        Classroom,
        on_delete=models.PROTECT,
        related_name='attendance_sessions',
    )
    session_token = models.UUIDField(default=uuid.uuid4, unique=True, db_index=True)
    is_active = models.BooleanField(default=True, db_index=True)
    started_at = models.DateTimeField(default=timezone.now)
    expires_at = models.DateTimeField()
    ended_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ['-started_at']
        indexes = [
            models.Index(fields=['professor', 'is_active', '-started_at'], name='sess_prof_act_idx'),
        ]

    def is_valid_now(self) -> bool:
        """Return True only when active and within expiration window."""
        return bool(self.is_active and timezone.now() <= self.expires_at)

    def __str__(self):
        return f'{self.subject.name} @ {self.classroom.name} ({self.started_at:%Y-%m-%d %H:%M})'


class Attendance(models.Model):
    STATUS_CHOICES = (('Present', 'Present'), ('Absent', 'Absent'))

    student = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name='attendances',
        limit_choices_to={'userprofile__user_type': 'Student'},
    )

    subject = models.ForeignKey(Subject, on_delete=models.CASCADE, null=True, blank=True)
    professor = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='marked_attendances',
        limit_choices_to={'userprofile__user_type': 'Professor'},
    )
    classroom = models.ForeignKey(
        Classroom,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='attendances',
    )
    session = models.ForeignKey(
        AttendanceSession,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='attendances',
    )
    date = models.DateField(default=timezone.localdate)
    time = models.TimeField(default=current_local_time)
    marked_at = models.DateTimeField(null=True, blank=True)
    status = models.CharField(max_length=10, choices=STATUS_CHOICES, default='Present')

    face_verified = models.BooleanField(default=False)
    location_verified = models.BooleanField(default=False)
    student_latitude = models.DecimalField(max_digits=9, decimal_places=6, null=True, blank=True)
    student_longitude = models.DecimalField(max_digits=9, decimal_places=6, null=True, blank=True)
    distance_meters = models.FloatField(null=True, blank=True)
    gps_accuracy_meters = models.FloatField(null=True, blank=True)

    class Meta:
        # Preserves unique daily per-student per-subject constraint for backward compatibility.
        unique_together = ('student', 'subject', 'date')
        indexes = [
            models.Index(fields=['subject', 'date', '-time'], name='att_subj_date_time_idx'),
            models.Index(fields=['student', 'date'], name='att_stud_date_idx'),
            models.Index(fields=['session', 'status'], name='att_session_status_idx'),
        ]

    def __str__(self):
        subject_name = self.subject.name if self.subject else 'General'
        return f'{self.student.username} - {subject_name} - {self.date}'


class AttendanceVerificationLog(models.Model):
    """Audit trail of passed and failed QR, GPS, and Face verification attempts."""

    STEP_CHOICES = (
        ('qr', 'QR'),
        ('location', 'Location'),
        ('face', 'Face'),
        ('submit', 'Submit'),
    )
    OUTCOME_CHOICES = (
        ('passed', 'Passed'),
        ('failed', 'Failed'),
    )

    student = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name='verification_logs',
    )
    session = models.ForeignKey(
        AttendanceSession,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='verification_logs',
    )
    step = models.CharField(max_length=20, choices=STEP_CHOICES)
    outcome = models.CharField(max_length=10, choices=OUTCOME_CHOICES)
    reason = models.CharField(max_length=255)
    latitude = models.DecimalField(max_digits=9, decimal_places=6, null=True, blank=True)
    longitude = models.DecimalField(max_digits=9, decimal_places=6, null=True, blank=True)
    distance_meters = models.FloatField(null=True, blank=True)
    accuracy_meters = models.FloatField(null=True, blank=True)
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['student', '-created_at'], name='verlog_stud_time_idx'),
            models.Index(fields=['session', 'outcome'], name='verlog_sess_out_idx'),
        ]

    def __str__(self):
        return f'{self.student.username} [{self.step}:{self.outcome}] - {self.reason}'
