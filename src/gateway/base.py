from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Protocol


class GatewayError(Exception):
    """Raised when the payment provider rejects or fails an operation."""


class WebhookVerificationError(Exception):
    """Raised when a webhook signature is missing or invalid."""


class PaymentEventType(str, Enum):
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"


@dataclass
class PaymentIntent:
    gateway_reference: str
    client_secret: str | None
    status: str


@dataclass
class WebhookEvent:
    """Provider-agnostic view of a verified webhook, so the handler never
    depends on a specific gateway's payload shape."""

    event_type: PaymentEventType
    gateway_reference: str
    raw: dict = field(default_factory=dict)


class PaymentGateway(Protocol):
    async def create_deposit_intent(
        self,
        amount: Decimal,
        currency: str,
        metadata: dict,
    ) -> PaymentIntent: ...

    async def create_payout(
        self,
        amount: Decimal,
        destination: dict,
        metadata: dict,
    ) -> PaymentIntent: ...

    def verify_webhook(self, payload: bytes, signature: str) -> WebhookEvent: ...
