"""Stripe implementation of the PaymentGateway protocol.

Kept intentionally thin: it maps our domain calls onto Stripe's REST API via
httpx and normalises webhooks into a provider-agnostic `WebhookEvent`. The
base URL is injectable so tests can drive it with `respx`/`httpx.MockTransport`
without touching the network.
"""
import json
from decimal import Decimal

import httpx

from src.gateway.base import (
    GatewayError,
    PaymentEventType,
    PaymentGateway,
    PaymentIntent,
    WebhookEvent,
    WebhookVerificationError,
)
from src.gateway.signing import verify_signature

_STRIPE_API_BASE = "https://api.stripe.com"

# Stripe event → normalized event type.
_EVENT_MAP = {
    "payment_intent.succeeded": PaymentEventType.SUCCEEDED,
    "payment_intent.payment_failed": PaymentEventType.FAILED,
    "payout.paid": PaymentEventType.SUCCEEDED,
    "payout.failed": PaymentEventType.FAILED,
}


def _to_minor_units(amount: Decimal) -> int:
    """Stripe expects amounts in the smallest currency unit (e.g. cents)."""
    return int((amount * 100).to_integral_value())


class StripeGateway:
    def __init__(
        self,
        api_key: str,
        webhook_secret: str,
        *,
        base_url: str = _STRIPE_API_BASE,
        client: httpx.AsyncClient | None = None,
    ):
        self._api_key = api_key
        self._webhook_secret = webhook_secret
        self._base_url = base_url
        self._client = client

    async def _post(self, path: str, data: dict) -> dict:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        client = self._client or httpx.AsyncClient(base_url=self._base_url)
        try:
            resp = await client.post(path, data=data, headers=headers)
        except httpx.HTTPError as exc:
            raise GatewayError(f"Stripe request failed: {exc}") from exc
        finally:
            if self._client is None:
                await client.aclose()

        if resp.status_code >= 400:
            raise GatewayError(f"Stripe error {resp.status_code}: {resp.text}")
        return resp.json()

    async def create_deposit_intent(
        self, amount: Decimal, currency: str, metadata: dict
    ) -> PaymentIntent:
        payload = {
            "amount": _to_minor_units(amount),
            "currency": currency.lower(),
            **{f"metadata[{k}]": str(v) for k, v in metadata.items()},
        }
        body = await self._post("/v1/payment_intents", payload)
        return PaymentIntent(
            gateway_reference=body["id"],
            client_secret=body.get("client_secret"),
            status=body.get("status", "requires_payment_method"),
        )

    async def create_payout(
        self, amount: Decimal, destination: dict, metadata: dict
    ) -> PaymentIntent:
        payload = {
            "amount": _to_minor_units(amount),
            "currency": str(destination.get("currency", "brl")).lower(),
            **{f"metadata[{k}]": str(v) for k, v in metadata.items()},
        }
        body = await self._post("/v1/payouts", payload)
        return PaymentIntent(
            gateway_reference=body["id"],
            client_secret=None,
            status=body.get("status", "pending"),
        )

    def verify_webhook(self, payload: bytes, signature: str) -> WebhookEvent:
        verify_signature(self._webhook_secret, payload, signature)

        event = json.loads(payload)
        event_type = _EVENT_MAP.get(event.get("type", ""), PaymentEventType.UNKNOWN)
        obj = event.get("data", {}).get("object", {})
        reference = obj.get("id", "")
        if not reference:
            raise WebhookVerificationError("Webhook missing object id")
        return WebhookEvent(event_type=event_type, gateway_reference=reference, raw=event)


# Static type check: StripeGateway satisfies the PaymentGateway protocol.
_: PaymentGateway = StripeGateway("", "")
