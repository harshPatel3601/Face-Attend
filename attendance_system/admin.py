from django.contrib import admin

from .models import (
    Attendance,
    AttendanceSession,
    AttendanceVerificationLog,
    Classroom,
    Subject,
    UserProfile,
)

admin.site.register(UserProfile)
admin.site.register(Subject)
admin.site.register(Classroom)
admin.site.register(AttendanceSession)
admin.site.register(Attendance)
admin.site.register(AttendanceVerificationLog)
