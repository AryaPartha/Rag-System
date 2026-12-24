from django.db import models


class Document(models.Model):
    """Represents an uploaded document (PDF, CSV, or XLSX)."""

    STATUS_PENDING = "pending"
    STATUS_PROCESSING = "processing"
    STATUS_READY = "ready"
    STATUS_ERROR = "error"

    STATUS_CHOICES = [
        (STATUS_PENDING, "Pending"),
        (STATUS_PROCESSING, "Processing"),
        (STATUS_READY, "Ready"),
        (STATUS_ERROR, "Error"),
    ]

    FILE_TYPE_PDF = "pdf"
    FILE_TYPE_CSV = "csv"
    FILE_TYPE_XLSX = "xlsx"

    FILE_TYPE_CHOICES = [
        (FILE_TYPE_PDF, "PDF"),
        (FILE_TYPE_CSV, "CSV"),
        (FILE_TYPE_XLSX, "Excel (.xlsx)"),
    ]

    title = models.CharField(max_length=255)
    file = models.FileField(upload_to="documents/")
    file_type = models.CharField(max_length=10, choices=FILE_TYPE_CHOICES, default=FILE_TYPE_PDF)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default=STATUS_PENDING)
    chunk_count = models.IntegerField(default=0)
    row_count = models.IntegerField(default=0)
    schema_summary = models.JSONField(default=dict, blank=True)
    table_db_path = models.CharField(max_length=500, blank=True)
    error_message = models.TextField(blank=True)

    class Meta:
        ordering = ["-uploaded_at"]

    def __str__(self):
        return self.title


class ChatSession(models.Model):
    """Groups messages into a conversation."""

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Session {self.id} ({self.created_at:%Y-%m-%d %H:%M})"


class ChatMessage(models.Model):
    """A single question/answer pair."""

    ROLE_USER = "user"
    ROLE_ASSISTANT = "assistant"

    session = models.ForeignKey(ChatSession, on_delete=models.CASCADE, related_name="messages")
    role = models.CharField(max_length=20)
    content = models.TextField()
    sources = models.JSONField(default=list)   # list of {title, text, score} dicts
    metadata = models.JSONField(default=dict, blank=True)  # {route, method_label, files, query_used, truncated}
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at"]

    def __str__(self):
        return f"{self.role}: {self.content[:60]}"
