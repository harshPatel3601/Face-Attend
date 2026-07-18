from django.db import models
from django.contrib.auth.models import User

class UserProfile(models.Model):
    USER_TYPES = (('Student', 'Student'), ('Professor', 'Professor'))
    user = models.OneToOneField(User, on_delete=models.CASCADE)
    user_type = models.CharField(max_length=10, choices=USER_TYPES)
    
    # Updated: roll_no is often what your AI script uses as the 'ID' 
    roll_no = models.CharField(max_length=20, blank=True, null=True)
    department = models.CharField(max_length=100)
    
    # Optional: Add this if you want to store the "Master Photo" in the database
    # image = models.ImageField(upload_to='profile_pics/', blank=True, null=True)

    def __str__(self):
        return f"{self.user.username} ({self.user_type})"

class Subject(models.Model):
    name = models.CharField(max_length=100)
    professor = models.ForeignKey(
        User, 
        on_delete=models.CASCADE, 
        limit_choices_to={'userprofile__user_type': 'Professor'}
    )

    def __str__(self):
        return self.name

class Attendance(models.Model):
    STATUS_CHOICES = (('Present', 'Present'), ('Absent', 'Absent'))
    
    student = models.ForeignKey(
        User, 
        on_delete=models.CASCADE, 
        related_name='attendances',
        limit_choices_to={'userprofile__user_type': 'Student'}
    )
    
    subject = models.ForeignKey(Subject, on_delete=models.CASCADE, null=True, blank=True)
    date = models.DateField(auto_now_add=True)
    time = models.TimeField(auto_now_add=True)
    status = models.CharField(max_length=10, choices=STATUS_CHOICES, default='Present')

    class Meta:
        # Crucial for face recognition: prevents the AI from creating 
        # 100 logs if a student stands in front of the camera for 1 minute.
        unique_together = ('student', 'subject', 'date')

    def __str__(self):
        subject_name = self.subject.name if self.subject else "General"
        return f"{self.student.username} - {subject_name} - {self.date}"