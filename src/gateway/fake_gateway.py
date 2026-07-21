"""In-memory gateway for local development and end-to-end tests.

Selected with `GATEWAY_PROVIDER=fake`, it lets `docker compose up` and the
integration suite run a full deposit → webhook → balance flow with no external
account or network. It shares the real HMAC scheme (see `signing.py`) so a
webhook it verifies is signed exactly like Stripe's.
"""
import json
import uuid
from decimal import Decimal

from src.gateway.base import (
    PaymentEventType,
    PaymentGateway,
    PaymentIntent,
    WebhookEvent,
)
from src.gateway.signing import sign_payload, verify_signature


class FakeGateway:
    def __init__(self, webhook_secret: str = "whsec_fake"):
        self.webhook_secret = webhook_secret

    async def create_deposit_intent(
        self, amount: Decimal, currency: str, metadata: dict
    ) -> PaymentIntent:
        ref = f"pi_fake_{uuid.uuid4().hex}"
        return PaymentIntent(gateway_reference=ref, client_secret=f"{ref}_secret", status="requires_confirmation")

    async def create_payout(
        self, amount: Decimal, destination: dict, metadata: dict
    ) -> PaymentIntent:
        ref = f"po_fake_{uuid.uuid4().hex}"
        return PaymentIntent(gateway_reference=ref, client_secret=None, status="paid")

    def verify_webhook(self, payload: bytes, signature: str) -> WebhookEvent:
        verify_signature(self.webhook_secret, payload, signature)
        event = json.loads(payload)
        mapping = {
            "payment_intent.succeeded": PaymentEventType.SUCCEEDED,
            "payment_intent.payment_failed": PaymentEventType.FAILED,
        }
        event_type = mapping.get(event.get("type", ""), PaymentEventType.UNKNOWN)
        reference = event.get("data", {}).get("object", {}).get("id", "")
        return WebhookEvent(event_type=event_type, gateway_reference=reference, raw=event)

    # --- test/dev helpers -------------------------------------------------
    def build_signed_event(
        self, gateway_reference: str, *, succeeded: bool = True
    ) -> tuple[bytes, str]:
        """Returns (payload, signature) for a webhook confirming `gateway_reference`."""
        event = {
            "type": "payment_intent.succeeded" if succeeded else "payment_intent.payment_failed",
            "data": {"object": {"id": gateway_reference}},
        }
        payload = json.dumps(event).encode()
        return payload, sign_payload(self.webhook_secret, payload)


_: PaymentGateway = FakeGateway()
