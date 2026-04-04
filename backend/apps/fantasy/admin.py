from django.contrib import admin
from .models import FPLPlayer


@admin.register(FPLPlayer)
class FPLPlayerAdmin(admin.ModelAdmin):
    list_display = ('web_name', 'team_short', 'position', 'total_points', 'price', 'form', 'minutes')
    list_filter = ('position', 'team_short')
    search_fields = ('web_name', 'first_name', 'second_name')
