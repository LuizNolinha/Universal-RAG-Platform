"""Unit tests verifying structured logging redacts API keys and tokens."""

from __future__ import annotations

from app.core.logging import REDACTED, redact_secrets_processor


def test_redact_secrets_masks_sensitive_keys_and_nested_values() -> None:
    payload = {
        "event": "provider_call",
        "api_key": "sk-proj-1234567890abcdef123456",
        "headers": {
            "Authorization": "Bearer super-secret-jwt-token",
            "X-Goog-Api-Key": "AIzaSyDummyKeyValue1234567890abcd",
            "Content-Type": "application/json",
        },
        "message": "Using sk-1234567890abcdef1234 to call provider",
    }

    result = redact_secrets_processor(None, "info", payload)

    assert result["api_key"] == REDACTED
    assert result["headers"]["Authorization"] == REDACTED
    assert result["headers"]["X-Goog-Api-Key"] == REDACTED
    assert result["headers"]["Content-Type"] == "application/json"
    assert "sk-1234567890abcdef1234" not in result["message"]
    assert REDACTED in result["message"]
