import logging

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from src.database import get_session
from src.gateway.base import PaymentEventType, PaymentGateway, WebhookVerificationError
from src.gateway.factory import get_gateway
from src.wallet.models import TransactionStatus, TransactionType
from src.wallet.repository import WalletRepository

logger = logging.getLogger("wallet.webhook")

router = APIRouter()

_TERMINAL = {TransactionStatus.COMPLETED, TransactionStatus.FAILED, TransactionStatus.REVERSED}


@router.post("/webhooks/gateway", status_code=status.HTTP_200_OK)
async def receive_webhook(
    request: Request,
    session: AsyncSession = Depends(get_session),
    gateway: PaymentGateway = Depends(get_gateway),
):
    """D-05: verify the signature, then apply the event idempotently.

    Idempotency key is `gateway_reference`: once a transaction reaches a
    terminal state, redelivered events are acknowledged without any mutation.
    """
    raw_body = await request.body()
    signature = request.headers.get("stripe-signature", "")

    try:
        event = gateway.verify_webhook(raw_body, signature)
    except WebhookVerificationError as exc:
        logger.warning("webhook.invalid_signature error=%s", exc)
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    repo = WalletRepository(session)
    tx = await repo.get_by_gateway_reference(event.gateway_reference)
    if tx is None:
        logger.info("webhook.unknown_reference ref=%s", event.gateway_reference)
        return {"status": "ignored"}

    if tx.status in _TERMINAL:
        logger.info("webhook.duplicate ref=%s tx=%s status=%s", event.gateway_reference, tx.id, tx.status)
        return {"status": "already_processed"}

    # Only deposits are confirmed asynchronously here; withdrawals settle
    # synchronously in the service layer.
    if tx.type == TransactionType.DEPOSIT and event.event_type == PaymentEventType.SUCCEEDED:
        wallet = await repo.get_for_update(tx.wallet_id)
        balance_before = wallet.balance
        wallet.balance = balance_before + tx.amount
        tx.balance_before = balance_before
        tx.balance_after = wallet.balance
        tx.status = TransactionStatus.COMPLETED
        await session.commit()
        logger.info("webhook.deposit_credited wallet=%s tx=%s amount=%s", wallet.id, tx.id, tx.amount)
        return {"status": "processed"}

    if event.event_type == PaymentEventType.FAILED:
        tx.status = TransactionStatus.FAILED
        await session.commit()
        logger.info("webhook.deposit_failed tx=%s", tx.id)
        return {"status": "processed"}

    return {"status": "ignored"}
