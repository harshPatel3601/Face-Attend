import hmac
import re

from django import forms
from django.conf import settings
from django.contrib.auth.models import User
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.db import transaction

from .models import Classroom, Subject, UserProfile

_UNSAFE_TEXT_RE = re.compile(r'[<>\x00-\x1f\x7f]')
_ROLL_NO_RE = re.compile(r'^[A-Za-z0-9_-]{1,20}$')


def _sanitize_text(value: str, field_label: str) -> str:
    """Trim whitespace and reject HTML brackets or control characters."""
    cleaned = (value or '').strip()
    if _UNSAFE_TEXT_RE.search(cleaned):
        raise ValidationError(f'{field_label} contains invalid characters.')
    return cleaned


class RegistrationForm(forms.ModelForm):
    first_name = forms.CharField(max_length=150, required=True)
    last_name = forms.CharField(max_length=150, required=True)
    email = forms.EmailField(max_length=254, required=True)
    password = forms.CharField(
        widget=forms.PasswordInput(
            attrs={
                'class': 'rounded-lg border-gray-300 w-full',
                'autocomplete': 'new-password',
            }
        )
    )
    user_type = forms.ChoiceField(choices=(('Student', 'Student'),))
    department = forms.CharField(max_length=100)
    roll_no = forms.CharField(max_length=20, required=False, help_text='Required for Students')
    subject_name = forms.CharField(
        max_length=100, required=False, help_text='Required for Professors'
    )
    professor_code = forms.CharField(
        max_length=100,
        required=False,
        widget=forms.PasswordInput(attrs={'placeholder': 'Required for Professor accounts'}),
        help_text='Access code required for Professor registration',
    )

    class Meta:
        model = User
        fields = ['username', 'first_name', 'last_name', 'email', 'password']

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(settings, 'PROFESSOR_REGISTRATION_CODE', ''):
            self.fields['user_type'].choices = UserProfile.USER_TYPES
        else:
            self.fields['user_type'].choices = (('Student', 'Student'),)

    def clean_first_name(self):
        return _sanitize_text(self.cleaned_data.get('first_name', ''), 'First name')

    def clean_last_name(self):
        return _sanitize_text(self.cleaned_data.get('last_name', ''), 'Last name')

    def clean_email(self):
        email = (self.cleaned_data.get('email') or '').strip().lower()
        if User.objects.filter(email__iexact=email).exists():
            raise ValidationError('An account with this email already exists.')
        return email

    def clean_department(self):
        return _sanitize_text(self.cleaned_data.get('department', ''), 'Department')

    def clean(self):
        cleaned_data = super().clean()
        user_type = cleaned_data.get('user_type')
        roll_no = _sanitize_text(cleaned_data.get('roll_no') or '', 'Roll Number')
        subject_name = _sanitize_text(cleaned_data.get('subject_name') or '', 'Subject')
        professor_code = (cleaned_data.get('professor_code') or '').strip()
        password = cleaned_data.get('password')

        cleaned_data['roll_no'] = roll_no or None
        cleaned_data['subject_name'] = subject_name

        # Enforce Django's AUTH_PASSWORD_VALIDATORS on registration
        if password:
            candidate_user = User(
                username=cleaned_data.get('username', ''),
                first_name=cleaned_data.get('first_name', ''),
                last_name=cleaned_data.get('last_name', ''),
                email=cleaned_data.get('email', ''),
            )
            try:
                validate_password(password, user=candidate_user)
            except ValidationError as exc:
                for msg in exc.messages:
                    self.add_error('password', msg)

        if user_type == 'Student':
            if not roll_no:
                self.add_error('roll_no', 'Students must have a Roll Number.')
            elif not _ROLL_NO_RE.match(roll_no):
                self.add_error(
                    'roll_no',
                    'Roll Number may only contain letters, numbers, hyphens, and underscores.',
                )
            elif UserProfile.objects.filter(
                roll_no__iexact=roll_no, user_type='Student'
            ).exists():
                self.add_error('roll_no', 'This Roll Number is already registered.')
        elif user_type == 'Professor':
            required_code = getattr(settings, 'PROFESSOR_REGISTRATION_CODE', '')
            if not required_code:
                self.add_error(
                    'user_type',
                    'Professor self-registration is disabled. Contact an administrator.',
                )
            elif not hmac.compare_digest(professor_code, required_code):
                self.add_error('professor_code', 'Invalid Professor access code.')

            if not subject_name:
                self.add_error('subject_name', 'Professors must enter a Subject.')

            cleaned_data['roll_no'] = None
        else:
            self.add_error('user_type', 'Invalid account type.')

        return cleaned_data

    @transaction.atomic
    def save(self, commit=True):
        user = super().save(commit=False)
        user.set_password(self.cleaned_data['password'])

        if commit:
            user.save()

            UserProfile.objects.create(
                user=user,
                user_type=self.cleaned_data['user_type'],
                department=self.cleaned_data['department'],
                roll_no=self.cleaned_data.get('roll_no'),
            )

            if self.cleaned_data['user_type'] == 'Professor':
                Subject.objects.create(
                    name=self.cleaned_data['subject_name'],
                    professor=user,
                )

        return user


class ClassroomForm(forms.ModelForm):
    class Meta:
        model = Classroom
        fields = [
            'name',
            'latitude',
            'longitude',
            'allowed_radius_meters',
            'max_gps_accuracy_meters',
        ]
        widgets = {
            'name': forms.TextInput(attrs={'placeholder': 'e.g. Room CS-204'}),
            'latitude': forms.NumberInput(attrs={'step': '0.000001', 'placeholder': 'e.g. 23.022505'}),
            'longitude': forms.NumberInput(attrs={'step': '0.000001', 'placeholder': 'e.g. 72.571362'}),
            'allowed_radius_meters': forms.NumberInput(attrs={'min': '10', 'max': '5000'}),
            'max_gps_accuracy_meters': forms.NumberInput(attrs={'min': '5', 'max': '1000'}),
        }

    def __init__(self, *args, professor=None, **kwargs):
        self.professor = professor
        super().__init__(*args, **kwargs)
        if not (self.instance and self.instance.pk):
            self.fields['max_gps_accuracy_meters'].initial = 250
            self.initial.setdefault('max_gps_accuracy_meters', 250)

    def clean_name(self):
        name = _sanitize_text(self.cleaned_data.get('name', ''), 'Classroom name')
        if not name:
            raise ValidationError('Classroom name is required.')
        if self.professor is not None:
            qs = Classroom.objects.filter(professor=self.professor, name__iexact=name)
            if self.instance and self.instance.pk:
                qs = qs.exclude(pk=self.instance.pk)
            if qs.exists():
                raise ValidationError('You already have a classroom with this name.')
        return name

    def clean_latitude(self):
        lat = self.cleaned_data.get('latitude')
        if lat is None or lat < -90 or lat > 90:
            raise ValidationError('Latitude must be between -90 and 90.')
        return lat

    def clean_longitude(self):
        lon = self.cleaned_data.get('longitude')
        if lon is None or lon < -180 or lon > 180:
            raise ValidationError('Longitude must be between -180 and 180.')
        return lon

    def clean_allowed_radius_meters(self):
        radius = self.cleaned_data.get('allowed_radius_meters')
        if radius is None or radius < 10 or radius > 5000:
            raise ValidationError('Allowed radius must be between 10 and 5000 meters.')
        return radius

    def clean_max_gps_accuracy_meters(self):
        accuracy = self.cleaned_data.get('max_gps_accuracy_meters')
        if accuracy is None or accuracy < 5 or accuracy > 1000:
            raise ValidationError('Max GPS accuracy threshold must be between 5 and 1000 meters.')
        return accuracy


class AttendanceSessionForm(forms.Form):
    subject = forms.ModelChoiceField(queryset=Subject.objects.none())
    classroom = forms.ModelChoiceField(queryset=Classroom.objects.none())
    duration_minutes = forms.IntegerField(min_value=1, max_value=120, initial=15)

    def __init__(self, *args, professor=None, **kwargs):
        super().__init__(*args, **kwargs)
        if professor is not None:
            self.fields['subject'].queryset = Subject.objects.filter(professor=professor).order_by('id')
            self.fields['classroom'].queryset = Classroom.objects.filter(professor=professor).order_by('name')
