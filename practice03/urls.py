"""
URL configuration for practice03 project.
"""
import importlib.util

from django.conf import settings
from django.contrib import admin
from django.urls import include, path, re_path
from django.views.static import serve

urlpatterns = [
    path(settings.ADMIN_URL, admin.site.urls),
    path('', include('attendance_system.urls')),
]

# Local fallback when WhiteNoise is not yet installed in local dev with DEBUG=False
if importlib.util.find_spec('whitenoise') is None and not settings.IS_VERCEL:
    urlpatterns.append(
        re_path(
            r'^static/(?P<path>.*)$',
            serve,
            {'document_root': settings.BASE_DIR / 'static'},
        )
    )

handler403 = 'attendance_system.views.custom_403_view'
handler404 = 'attendance_system.views.custom_404_view'
handler500 = 'attendance_system.views.custom_500_view'
