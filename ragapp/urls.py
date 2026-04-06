from django.urls import path
from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("upload/", views.upload_document, name="upload"),
    path("delete/<int:doc_id>/", views.delete_document, name="delete_document"),
    path("status/<int:doc_id>/", views.document_status, name="document_status"),
    path("chat/", views.chat, name="chat"),
    path("ask/", views.ask, name="ask"),
    path("chat/clear/", views.clear_chat, name="clear_chat"),
]
