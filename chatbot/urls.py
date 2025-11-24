"""
URL configuration for chatbot app
"""
from django.urls import path
from . import views

app_name = 'chatbot'

urlpatterns = [
    path('chat', views.ChatView.as_view(), name='chat'),
    path('health', views.HealthView.as_view(), name='health'),
]

