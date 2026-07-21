import json
import time
from decimal import Decimal
from urllib.parse import parse_qs

import httpx
import pytest
import pytest_asyncio

from src.gateway.base import GatewayError, PaymentEventType, WebhookVerificationError
from src.gateway.signing import sign_payload
from src.gateway.stripe_gateway import StripeGateway

API_KEY = "sk"
WEBHOOK_SECRET = ""
BASE_URL = "https://api.stripe.com"


class FakeStripeAPI:
    """MockTransport handler: records the request, replies with what the test queued."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.gateway: StripeGateway
        self._response = httpx.Response(200, json={"id": "pi_default"})
        self._error: Exception | None = None

    def returns(self, **body) -> None:
        self._response = httpx.Response(200, json=body)

    def fails(self, status_code: int, text: str = "error") -> None:
        self._response = httpx.Response(status_code, text=text)

    def raises(self, error: Exception) -> None:
        self._error = error

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self._error:
            raise self._error
        return self._response

    @property
    def path(self) -> str:
        return self.requests[-1].url.path

    @property
    def form(self) -> dict[str, str]:
        parsed = parse_qs(self.requests[-1].content.decode())
        return {k: v[0] for k, v in parsed.items()}

    @property
    def headers(self) -> httpx.Headers:
        return self.requests[-1].headers


@pytest_asyncio.fixture
async def api():
    fake = FakeStripeAPI()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(fake), base_url=BASE_URL
    ) as client:
        fake.gateway = StripeGateway(API_KEY, WEBHOOK_SECRET, base_url=BASE_URL, client=client)
        yield fake


@pytest.fixture
def gateway() -> StripeGateway:
    return StripeGateway(API_KEY, WEBHOOK_SECRET)


def signed(event: dict, *, secret: str = WEBHOOK_SECRET, timestamp: int | None = None):
    payload = json.dumps(event).encode()
    return payload, sign_payload(secret, payload, timestamp)


def event(event_type: str, object_id: str = "pi_abc123") -> dict:
    return {"type": event_type, "data": {"object": {"id": object_id}}}


class TestRequests:
    async def test_deposit_request_is_shaped_for_stripe(self, api):
        api.returns(id="pi_abc123", client_secret="cs_1", status="requires_confirmation")

        intent = await api.gateway.create_deposit_intent(
            Decimal("100.00"), "BRL", {"wallet_id": "w1"}
        )

        assert api.path == "/v1/payment_intents"
        assert api.form["amount"] == "10000"  # cents
        assert api.form["currency"] == "brl"  # lowercase
        assert api.form["metadata[wallet_id]"] == "w1"
        assert api.headers["Authorization"] == f"Bearer {API_KEY}"
        assert (intent.gateway_reference, intent.client_secret) == ("pi_abc123", "cs_1")
        assert intent.status == "requires_confirmation"

    @pytest.mark.parametrize("amount,expected", [("0.01", "1"), ("999999.99", "99999999")])
    async def test_converts_decimals_without_float_drift(self, api, amount, expected):
        await api.gateway.create_deposit_intent(Decimal(amount), "BRL", {})

        assert api.form["amount"] == expected

    async def test_defaults_when_stripe_omits_optional_fields(self, api):
        api.returns(id="pi_1")

        intent = await api.gateway.create_deposit_intent(Decimal("5.00"), "BRL", {})

        assert intent.status == "requires_payment_method"
        assert intent.client_secret is None

    async def test_payout_request_is_shaped_for_stripe(self, api):
        api.returns(id="po_xyz789", status="paid")

        intent = await api.gateway.create_payout(
            Decimal("40.00"), {"pix_key": "user@example.com", "currency": "BRL"}, {}
        )

        assert api.path == "/v1/payouts"
        assert api.form["amount"] == "4000"
        assert intent.gateway_reference == "po_xyz789"
        assert intent.client_secret is None

    async def test_payout_falls_back_to_brl(self, api):
        await api.gateway.create_payout(Decimal("10.00"), {"pix_key": "x"}, {})

        assert api.form["currency"] == "brl"


class TestGatewayErrors:
    @pytest.mark.parametrize("status_code", [400, 402, 500])
    async def test_error_status_raises_gateway_error(self, api, status_code):
        api.fails(status_code, "card_declined")

        with pytest.raises(GatewayError) as exc:
            await api.gateway.create_deposit_intent(Decimal("10.00"), "BRL", {})

        assert str(status_code) in str(exc.value)

    async def test_network_failure_is_wrapped_as_gateway_error(self, api):
        # The service layer only compensates on GatewayError, so httpx types
        # must never reach it.
        api.raises(httpx.ConnectError("connection refused"))

        with pytest.raises(GatewayError):
            await api.gateway.create_deposit_intent(Decimal("10.00"), "BRL", {})


class TestVerifyWebhook:
    @pytest.mark.parametrize(
        "stripe_type,expected",
        [
            ("payment_intent.succeeded", PaymentEventType.SUCCEEDED),
            ("payment_intent.payment_failed", PaymentEventType.FAILED),
            ("payout.paid", PaymentEventType.SUCCEEDED),
            ("payout.failed", PaymentEventType.FAILED),
            # Stripe sends many types we don't act on; they must parse cleanly.
            ("customer.created", PaymentEventType.UNKNOWN),
        ],
    )
    def test_maps_stripe_events_to_domain_types(self, gateway, stripe_type, expected):
        raw = event(stripe_type)
        payload, signature = signed(raw)

        result = gateway.verify_webhook(payload, signature)

        assert result.event_type == expected
        assert result.gateway_reference == "pi_abc123"
        assert result.raw == raw

    def test_signature_from_wrong_secret_is_rejected(self, gateway):
        payload, signature = signed(event("payment_intent.succeeded"), secret="whsec_attacker")

        with pytest.raises(WebhookVerificationError):
            gateway.verify_webhook(payload, signature)

    def test_tampered_payload_is_rejected(self, gateway):
        payload, signature = signed(event("payment_intent.succeeded"))

        with pytest.raises(WebhookVerificationError):
            gateway.verify_webhook(payload.replace(b"pi_abc123", b"pi_attacker"), signature)

    @pytest.mark.parametrize("header", ["", "not-a-signature"])
    def test_missing_or_malformed_signature_is_rejected(self, gateway, header):
        payload, _ = signed(event("payment_intent.succeeded"))

        with pytest.raises(WebhookVerificationError):
            gateway.verify_webhook(payload, header)

    def test_stale_timestamp_is_rejected(self, gateway):
        payload, signature = signed(
            event("payment_intent.succeeded"), timestamp=int(time.time()) - 3600
        )

        with pytest.raises(WebhookVerificationError):
            gateway.verify_webhook(payload, signature)

    def test_event_without_object_id_is_rejected(self, gateway):
        payload, signature = signed({"type": "payment_intent.succeeded", "data": {"object": {}}})

        with pytest.raises(WebhookVerificationError):
            gateway.verify_webhook(payload, signature)
