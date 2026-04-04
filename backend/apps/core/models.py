from django.db import models


class Team(models.Model):
    name = models.CharField(max_length=100, unique=True)
    short_name = models.CharField(max_length=30, blank=True)
    elo_rating = models.FloatField(default=1500.0)

    class Meta:
        ordering = ['name']

    def __str__(self):
        return self.name


class Season(models.Model):
    code = models.CharField(max_length=10, unique=True, help_text="e.g. 2425 for 2024-25")
    start_year = models.IntegerField()
    end_year = models.IntegerField()

    class Meta:
        ordering = ['-start_year']

    def __str__(self):
        return f"{self.start_year}/{self.end_year}"
