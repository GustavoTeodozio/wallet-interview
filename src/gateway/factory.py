from functools import lru_cache

from src.config import settings
from src.gateway.base import PaymentGateway
from src.gateway.fake_gateway import FakeGateway
from src.gateway.stripe_gateway import StripeGateway


@lru_cache
def get_gateway() -> PaymentGateway:
    """Resolves the active PaymentGateway from configuration.

    Swapping providers is a config change only (`GATEWAY_PROVIDER`), never a
    code change — the rest of the app depends solely on the protocol.
    """
    provider = settings.gateway_provider.lower()

    if provider == "stripe":
        return StripeGateway(
            api_key=settings.stripe_secret_key,
            webhook_secret=settings.stripe_webhook_secret,
        )
    if provider == "fake":
        return FakeGateway(webhook_secret=settings.stripe_webhook_secret or "whsec_fake")
    if provider == "mercadopago":
        raise NotImplementedError(
            "Mercado Pago adapter not implemented in this submission; "
            "the PaymentGateway protocol makes it a drop-in addition."
        )
    raise ValueError(f"Unsupported gateway provider: {settings.gateway_provider!r}")
