from rest_framework import serializers
from .models import FPLPlayer


class FPLPlayerSerializer(serializers.ModelSerializer):
    class Meta:
        model = FPLPlayer
        fields = '__all__'
