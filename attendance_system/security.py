from functools import wraps
import hashlib

from django.conf import settings
from django.core.cache import cache
from django.http import HttpResponse, JsonResponse
from django.shortcuts import render


def get_client_ip(request) -> str:
    """
    Extract the client IP address using Vercel/proxy-verified headers first,
    avoiding spoofable leftmost X-Forwarded-For values.
    """
    for header in ('HTTP_X_VERCEL_FORWARDED_FOR', 'HTTP_X_REAL_IP'):
        value = request.META.get(header)
        if value:
            return value.split(',')[0].strip()

    xff = request.META.get('HTTP_X_FORWARDED_FOR')
    if xff:
        # Take the rightmost hop appended by the reverse proxy when no dedicated header exists
        return xff.split(',')[-1].strip()

    return request.META.get('REMOTE_ADDR', '0.0.0.0')


def _rate_limit_cache_key(scope: str, identifier: str) -> str:
    digest = hashlib.sha256(f'{scope}:{identifier}'.encode('utf-8')).hexdigest()
    return f'rl:{scope}:{digest}'


def check_rate_limit(scope: str, identifier: str, limit: int, window_seconds: int) -> tuple[bool, int]:
    """
    Increment a fixed-window counter in Django's cache.
    Returns (is_limited, current_count).
    """
    if not getattr(settings, 'RATE_LIMIT_ENABLED', True):
        return False, 0

    key = _rate_limit_cache_key(scope, identifier)
    added = cache.add(key, 1, timeout=window_seconds)
    if added:
        return False, 1

    try:
        count = cache.incr(key)
    except ValueError:
        cache.set(key, 1, timeout=window_seconds)
        count = 1

    return count > limit, count


def reset_rate_limit(scope: str, identifier: str) -> None:
    """Clear a rate-limit counter (e.g., after a successful login)."""
    cache.delete(_rate_limit_cache_key(scope, identifier))


def rate_limit(scope: str, limit: int, window_seconds: int, key_by: str = 'ip'):
    """
    Decorator applying fixed-window rate limiting to a Django view.
    key_by: 'ip', 'user', or 'user_or_ip'.
    """

    def decorator(view_func):
        @wraps(view_func)
        def _wrapped(request, *args, **kwargs):
            if key_by == 'user' and request.user.is_authenticated:
                identifier = f'u:{request.user.pk}'
            elif key_by == 'user_or_ip':
                identifier = (
                    f'u:{request.user.pk}'
                    if request.user.is_authenticated
                    else f'ip:{get_client_ip(request)}'
                )
            else:
                identifier = f'ip:{get_client_ip(request)}'

            limited, _ = check_rate_limit(scope, identifier, limit, window_seconds)
            if limited:
                if (
                    request.content_type == 'application/json'
                    or 'application/json' in request.headers.get('Accept', '')
                ):
                    return JsonResponse(
                        {
                            'status': 'error',
                            'message': 'Rate limit exceeded. Please slow down and try again shortly.',
                        },
                        status=429,
                    )
                return HttpResponse(
                    'Too many requests. Please wait a moment and try again.',
                    status=429,
                    content_type='text/plain',
                )

            return view_func(request, *args, **kwargs)

        return _wrapped

    return decorator


class SecurityHeadersMiddleware:
    """
    Enforce CSP, Permissions-Policy, no-store caching on authenticated/API routes,
    and brute-force rate limiting on the Django Admin login endpoint.
    """

    CSP_POLICY = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data: blob:; "
        "media-src 'self' blob:; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "form-action 'self'; "
        "frame-ancestors 'none'"
    )

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        admin_prefix = '/' + getattr(settings, 'ADMIN_URL', 'portal-mgmt-9x4k/').lstrip('/')
        if request.method == 'POST' and request.path.startswith(f'{admin_prefix}login'):
            ip = get_client_ip(request)
            limited, _ = check_rate_limit('admin_login', ip, limit=5, window_seconds=300)
            if limited:
                return render(
                    request,
                    '429.html',
                    {'message': 'Too many admin login attempts. Try again in 5 minutes.'},
                    status=429,
                )

        response = self.get_response(request)

        response.setdefault('Content-Security-Policy', self.CSP_POLICY)
        response.setdefault('Permissions-Policy', 'camera=(self), microphone=(), geolocation=(self)')
        response.setdefault('X-Content-Type-Options', 'nosniff')
        response.setdefault('Referrer-Policy', 'strict-origin-when-cross-origin')

        static_prefix = (
            settings.STATIC_URL
            if settings.STATIC_URL.startswith('/')
            else f'/{settings.STATIC_URL}'
        )
        is_static = request.path.startswith(static_prefix)

        if not is_static and (
            (getattr(request, 'user', None) is not None and request.user.is_authenticated)
            or request.path.startswith(
                (
                    '/process-',
                    '/train-model',
                    '/finish-attendance',
                    '/student/',
                    '/classroom',
                    '/session/',
                    admin_prefix,
                )
            )
        ):
            response['Cache-Control'] = 'no-store, no-cache, must-revalidate, private'
            response['Pragma'] = 'no-cache'

        return response
