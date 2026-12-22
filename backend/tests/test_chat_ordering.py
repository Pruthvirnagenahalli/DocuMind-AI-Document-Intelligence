from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import select

from backend.app.models import ChatMessage


def test_chat_ask_orders_user_before_assistant_same_tick(
    client, db_session, fake_llm_service, monkeypatch
):
    """
    Regression test: even when datetime.now() returns the exact same timestamp
    (matching Windows ~15.6 ms clock ticks), user messages must always precede
    their corresponding assistant messages in both DB reads and history replay.
    """
    fixed_now = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now if tz is not None else fixed_now.replace(tzinfo=None)

    monkeypatch.setattr("backend.app.api.chat.datetime", _FrozenDateTime)

    # Repeat multiple times so random UUIDv4 ordering cannot mask a tie bug.
    for idx in range(5):
        resp = client.post(
            "/api/chat/ask",
            json={"question": f"Frozen clock question {idx}"},
        )
        assert resp.status_code == 200
        session_id = UUID(resp.json()["session_id"])

        msgs = db_session.scalars(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        ).all()
        assert [m.role for m in msgs] == ["user", "assistant"]
        assert msgs[0].created_at < msgs[1].created_at

        # Also verify follow-up conversation history preserves user -> assistant order
        follow_up = client.post(
            "/api/chat/ask",
            json={"session_id": str(session_id), "question": f"Follow up {idx}"},
        )
        assert follow_up.status_code == 200
        api_msgs = client.get(f"/api/chat/sessions/{session_id}/messages").json()
        assert [m["role"] for m in api_msgs] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]
