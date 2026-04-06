from django.contrib import admin
from .models import Document, ChatSession, ChatMessage


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ("title", "status", "chunk_count", "uploaded_at")
    list_filter = ("status",)
    readonly_fields = ("uploaded_at", "chunk_count", "error_message")


@admin.register(ChatSession)
class ChatSessionAdmin(admin.ModelAdmin):
    list_display = ("id", "created_at")


@admin.register(ChatMessage)
class ChatMessageAdmin(admin.ModelAdmin):
    list_display = ("session", "role", "content_preview", "created_at")

    def content_preview(self, obj):
        return obj.content[:80]
    content_preview.short_description = "Content"
