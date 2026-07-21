import logging
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from src.gateway.base import GatewayError, PaymentGateway
from src.wallet.models import (
    Transaction,
    TransactionStatus,
    TransactionType,
    Wallet,
    WalletStatus,
)
from src.wallet.repository import WalletRepository
from src.wallet.schemas import DepositRequest, TransferRequest, WithdrawRequest

logger = logging.getLogger("wallet.service")


class InsufficientFundsError(Exception):
    pass


class WalletNotFoundError(Exception):
    pass


class WalletFrozenError(Exception):
    pass


class RecipientNotFoundError(Exception):
    pass


class InvalidTransferError(Exception):
    pass


class WalletService:
    def __init__(
        self,
        session: AsyncSession,
        gateway: PaymentGateway,
        repo: WalletRepository | None = None,
    ):
        # `repo` is injectable so domain logic can be unit-tested against an
        # in-memory fake with no database (TECHNICAL_SPEC §6).
        self.session = session
        self.gateway = gateway
        self.repo = repo or WalletRepository(session)

    async def get_wallet(self, user_id: uuid.UUID) -> Wallet:
        wallet = await self.repo.get_by_user_id(user_id)
        if not wallet:
            raise WalletNotFoundError(f"No wallet found for user {user_id}")
        return wallet

    async def deposit(self, user_id: uuid.UUID, request: DepositRequest) -> Transaction:
        """D-01..D-03: create a PENDING deposit and hand off to the gateway.

        The balance is only credited later, by the verified webhook — so no
        balance mutation (and no row lock) happens here.
        """
        wallet = await self.get_wallet(user_id)
        self._assert_active(wallet)

        intent = await self.gateway.create_deposit_intent(
            amount=request.amount,
            currency=request.currency,
            metadata={"wallet_id": str(wallet.id), "user_id": str(user_id)},
        )

        tx = await self.repo.create_transaction(
            wallet_id=wallet.id,
            type=TransactionType.DEPOSIT,
            amount=request.amount,
            balance_before=wallet.balance,
            balance_after=wallet.balance,  # unchanged until confirmation
            status=TransactionStatus.PENDING,
            description=request.description,
            gateway_reference=intent.gateway_reference,
            extra_data={"client_secret": intent.client_secret},
        )
        await self.session.commit()
        logger.info(
            "deposit.pending wallet=%s tx=%s amount=%s ref=%s",
            wallet.id, tx.id, request.amount, intent.gateway_reference,
        )
        return tx

    async def withdraw(self, user_id: uuid.UUID, request: WithdrawRequest) -> Transaction:
        """S-01..S-04: reserve the balance immediately, then call the gateway;
        restore the reservation if the payout fails."""
        wallet = await self.get_wallet(user_id)
        locked = await self.repo.get_for_update(wallet.id)
        self._assert_active(locked)

        # Capture the balance before any rollback: a rollback expires the ORM
        # object, and re-reading it would trigger IO outside the async context.
        balance_before = locked.balance
        if balance_before < request.amount:
            await self.session.rollback()
            raise InsufficientFundsError(
                f"Balance {balance_before} is below requested {request.amount}"
            )

        locked.balance = balance_before - request.amount  # reserve
        tx = await self.repo.create_transaction(
            wallet_id=locked.id,
            type=TransactionType.WITHDRAWAL,
            amount=request.amount,
            balance_before=balance_before,
            balance_after=locked.balance,
            status=TransactionStatus.PENDING,
            description=request.description,
            extra_data={"destination": request.destination},
        )
        await self.session.flush()

        try:
            intent = await self.gateway.create_payout(
                amount=request.amount,
                destination=request.destination,
                metadata={"wallet_id": str(locked.id), "transaction_id": str(tx.id)},
            )
        except GatewayError as exc:
            # Compensate: give the reserved funds back and record the failure.
            locked.balance = balance_before
            tx.status = TransactionStatus.FAILED
            tx.balance_after = balance_before
            tx.extra_data = {**(tx.extra_data or {}), "error": str(exc)}
            await self.session.commit()
            logger.warning("withdraw.failed wallet=%s tx=%s error=%s", locked.id, tx.id, exc)
            return tx

        tx.status = TransactionStatus.COMPLETED
        tx.gateway_reference = intent.gateway_reference
        await self.session.commit()
        logger.info(
            "withdraw.completed wallet=%s tx=%s amount=%s ref=%s",
            locked.id, tx.id, request.amount, intent.gateway_reference,
        )
        return tx

    async def transfer(
        self, sender_user_id: uuid.UUID, request: TransferRequest
    ) -> tuple[Transaction, Transaction]:
        """T-01..T-05: atomic internal debit + linked credit, no gateway call."""
        sender = await self.get_wallet(sender_user_id)
        recipient = await self.repo.get_by_user_email(request.recipient_email)
        if recipient is None:
            raise RecipientNotFoundError(request.recipient_email)
        if recipient.id == sender.id:
            raise InvalidTransferError("Cannot transfer to your own wallet")

        # Lock BOTH rows in a deterministic (id-ordered) sequence so concurrent
        # A→B and B→A transfers can never deadlock (TECHNICAL_SPEC §4.1).
        locked = await self._lock_in_order(sender.id, recipient.id)
        sender_w, recipient_w = locked[sender.id], locked[recipient.id]

        self._assert_active(sender_w)
        self._assert_active(recipient_w)

        # Capture balances before any rollback (see note in withdraw).
        sender_before = sender_w.balance
        recipient_before = recipient_w.balance
        if sender_before < request.amount:
            await self.session.rollback()
            raise InsufficientFundsError(
                f"Balance {sender_before} is below requested {request.amount}"
            )
        sender_w.balance = sender_before - request.amount
        recipient_w.balance = recipient_before + request.amount

        debit = await self.repo.create_transaction(
            wallet_id=sender_w.id,
            type=TransactionType.TRANSFER_DEBIT,
            amount=request.amount,
            balance_before=sender_before,
            balance_after=sender_w.balance,
            status=TransactionStatus.COMPLETED,
            description=request.description,
        )
        credit = await self.repo.create_transaction(
            wallet_id=recipient_w.id,
            type=TransactionType.TRANSFER_CREDIT,
            amount=request.amount,
            balance_before=recipient_before,
            balance_after=recipient_w.balance,
            status=TransactionStatus.COMPLETED,
            description=request.description,
            counterpart_transaction_id=debit.id,
        )
        debit.counterpart_transaction_id = credit.id
        await self.session.commit()
        logger.info(
            "transfer.completed from=%s to=%s amount=%s debit=%s credit=%s",
            sender_w.id, recipient_w.id, request.amount, debit.id, credit.id,
        )
        return debit, credit

    async def _lock_in_order(
        self, id_a: uuid.UUID, id_b: uuid.UUID
    ) -> dict[uuid.UUID, Wallet]:
        first, second = sorted((id_a, id_b), key=str)
        w_first = await self.repo.get_for_update(first)
        w_second = await self.repo.get_for_update(second)
        return {first: w_first, second: w_second}

    def _assert_active(self, wallet: Wallet) -> None:
        if wallet.status == WalletStatus.FROZEN:
            raise WalletFrozenError("Wallet is frozen")
        if wallet.status == WalletStatus.CLOSED:
            raise WalletFrozenError("Wallet is closed")
