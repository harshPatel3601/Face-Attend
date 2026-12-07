import hmac
import re

from django import forms
from django.conf import settings
from django.contrib.auth.models import User
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.db import transaction

from .models import Subject, UserProfile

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
