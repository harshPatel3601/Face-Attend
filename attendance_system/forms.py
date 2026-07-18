from django import forms
from django.contrib.auth.models import User
from .models import UserProfile, Subject

class RegistrationForm(forms.ModelForm):
    password = forms.CharField(widget=forms.PasswordInput(attrs={'class': 'rounded-lg border-gray-300 w-full'}))
    user_type = forms.ChoiceField(choices=UserProfile.USER_TYPES)
    department = forms.CharField(max_length=100)
    roll_no = forms.CharField(max_length=20, required=False, help_text="Required for Students")
    subject_name = forms.CharField(max_length=100, required=False, help_text="Required for Professors")

    class Meta:
        model = User
        fields = ['username', 'first_name', 'last_name', 'email', 'password']

    def clean(self):
        cleaned_data = super().clean()
        user_type = cleaned_data.get("user_type")
        roll_no = cleaned_data.get("roll_no")
        subject_name = cleaned_data.get("subject_name")

        # Student validation
        if user_type == 'Student':
            if not roll_no:
                self.add_error('roll_no', "Students must have a Roll Number.")
            else:
                # 🔥 Check duplicate roll number
                if UserProfile.objects.filter(
                    roll_no=roll_no,
                    user_type='Student'
                ).exists():
                    self.add_error('roll_no', "This Roll Number is already registered.")

        # Professor validation
        if user_type == 'Professor' and not subject_name:
            self.add_error('subject_name', "Professors must enter a Subject.")

        return cleaned_data

    def save(self, commit=True):
        user = super().save(commit=False)
        user.set_password(self.cleaned_data["password"])

        if commit:
            user.save()

            profile = UserProfile.objects.create(
                user=user,
                user_type=self.cleaned_data['user_type'],
                department=self.cleaned_data['department'],
                roll_no=self.cleaned_data.get('roll_no')
            )

            # If Professor → create Subject automatically
            if self.cleaned_data['user_type'] == 'Professor':
                Subject.objects.create(
                    name=self.cleaned_data['subject_name'],
                    professor=user
                )

        return user