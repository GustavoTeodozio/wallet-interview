"""Shared HMAC webhook signing/verification (Stripe-compatible scheme).

Both the real Stripe adapter and the local Fake gateway use this, and tests
import `sign_payload` to forge validly-signed webhooks without a provider.
"""
import hashlib
import hmac
import time

from src.gateway.base import WebhookVerificationError

DEFAULT_TOLERANCE_SECONDS = 5 * 60


def _expected_signature(secret: str, timestamp: int, payload: bytes) -> str:
    signed_payload = f"{timestamp}.".encode() + payload
    return hmac.new(secret.encode(), signed_payload, hashlib.sha256).hexdigest()


def sign_payload(secret: str, payload: bytes, timestamp: int | None = None) -> str:
    """Builds a `t=<ts>,v1=<hmac>` signature header for `payload`."""
    ts = timestamp if timestamp is not None else int(time.time())
    return f"t={ts},v1={_expected_signature(secret, ts, payload)}"


def verify_signature(
    secret: str,
    payload: bytes,
    signature: str,
    *,
    tolerance: int = DEFAULT_TOLERANCE_SECONDS,
) -> None:
    """Raises WebhookVerificationError unless `signature` is valid for `payload`."""
    if not signature:
        raise WebhookVerificationError("Missing signature header")

    parts = dict(item.split("=", 1) for item in signature.split(",") if "=" in item)
    timestamp, provided = parts.get("t"), parts.get("v1")
    if not timestamp or not provided:
        raise WebhookVerificationError("Malformed signature header")

    if abs(time.time() - int(timestamp)) > tolerance:
        raise WebhookVerificationError("Signature timestamp outside tolerance")

    expected = _expected_signature(secret, int(timestamp), payload)
    if not hmac.compare_digest(expected, provided):
        raise WebhookVerificationError("Signature mismatch")
