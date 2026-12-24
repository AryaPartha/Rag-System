import pytest
from django.urls import reverse

from ragapp.models import ChatMessage, ChatSession
from services import rag_pipeline as rp


def test_build_prompt_requests_short_answers_and_tables_only_for_data():
    prompt = rp.build_prompt("Summarize", [{"title": "doc", "text": "Hello"}])
    low = prompt.lower()
    assert "concise" in low or "short" in low
    assert "table" in low


@pytest.mark.django_db
def test_chat_history_escapes_script_and_onerror_in_server_html(client, monkeypatch):
    monkeypatch.setattr("django.test.client.store_rendered_templates", lambda *a, **kw: None)
    session = ChatSession.objects.create()
    s = client.session
    s["chat_session_id"] = session.id
    s.save()

    ChatMessage.objects.create(
        session=session,
        role=ChatMessage.ROLE_ASSISTANT,
        content="<script>alert(1)</script><img src=x onerror=alert(2)> **bold**",
        sources=[{"title": "<script>t</script>", "text": "<img src=x onerror=alert(3)>", "score": 0.9}],
    )

    html = client.get(reverse("chat")).content.decode("utf-8")
    # Server-side template auto-escaping prevents raw script/img execution before DOMPurify runs.
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<img src=x onerror=alert(2)>" not in html
    assert "&lt;img src=x onerror=alert(2)&gt;" in html
    assert "<script>t</script>" not in html
    assert "<img src=x onerror=alert(3)>" not in html
    # DOMPurify + marked wired with forbidden tags/attrs and saved-history rendering.
    assert "DOMPurify.sanitize" in html
    assert "FORBID_TAGS" in html
    assert "FORBID_ATTR" in html
    assert "md-content" in html
    assert "textContent" in html
