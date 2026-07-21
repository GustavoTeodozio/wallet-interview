"""
Unit tests for WalletService.

These tests do NOT use a real database or make real HTTP calls: the repository
and gateway are replaced by in-memory fakes, so the domain logic (balance math,
status transitions, compensation, atomicity) is exercised in isolation.
"""
import uuid
from decimal import Decimal

import pytest

from src.gateway.base import GatewayError, PaymentIntent
from src.wallet.models import (
    Transaction,
    TransactionStatus,
    TransactionType,
    Wallet,
    WalletStatus,
)
from src.wallet.schemas import DepositRequest, TransferRequest, WithdrawRequest
from src.wallet.service import (
    InsufficientFundsError,
    RecipientNotFoundError,
    WalletFrozenError,
    WalletNotFoundError,
    WalletService,
)

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def make_wallet(balance="0", *, status=WalletStatus.ACTIVE, user_id=None) -> Wallet:
    w = Wallet()
    w.id = uuid.uuid4()
    w.user_id = user_id or uuid.uuid4()
    w.balance = Decimal(balance)
    w.currency = "BRL"
    w.status = status
    return w


class FakeWalletRepository:
    """In-memory replacement for WalletRepository."""

    def __init__(self):
        self.by_id: dict[uuid.UUID, Wallet] = {}
        self.by_user: dict[uuid.UUID, Wallet] = {}
        self.by_email: dict[str, Wallet] = {}
        self.transactions: list[Transaction] = []

    def add_wallet(self, wallet: Wallet, email: str | None = None) -> None:
        self.by_id[wallet.id] = wallet
        self.by_user[wallet.user_id] = wallet
        if email:
            self.by_email[email] = wallet

    async def get_by_user_id(self, user_id):
        return self.by_user.get(user_id)

    async def get_by_user_email(self, email):
        return self.by_email.get(email)

    async def get_for_update(self, wallet_id):
        return self.by_id.get(wallet_id)

    async def create_transaction(self, **kwargs) -> Transaction:
        tx = Transaction(**kwargs)
        tx.id = uuid.uuid4()
        self.transactions.append(tx)
        return tx

    async def get_transaction(self, tx_id, wallet_id):
        for tx in self.transactions:
            if tx.id == tx_id and tx.wallet_id == wallet_id:
                return tx
        return None


class FakeSession:
    """No-op transaction boundary; the fakes hold state in memory."""

    async def commit(self):
        pass

    async def flush(self):
        pass

    async def rollback(self):
        pass


class FakeGateway:
    """Stub PaymentGateway returning predictable results without HTTP."""

    def __init__(self, *, payout_fails=False, watch: Wallet | None = None):
        self.payout_fails = payout_fails
        self.watch = watch
        self.balance_at_payout: Decimal | None = None

    async def create_deposit_intent(self, amount, currency, metadata):
        return PaymentIntent(gateway_reference="pi_test_123", client_secret="cs_test", status="requires_confirmation")

    async def create_payout(self, amount, destination, metadata):
        if self.watch is not None:
            self.balance_at_payout = self.watch.balance
        if self.payout_fails:
            raise GatewayError("payout declined")
        return PaymentIntent(gateway_reference="po_test_123", client_secret=None, status="paid")

    def verify_webhook(self, payload, signature):  # pragma: no cover - unused here
        raise NotImplementedError


def build_service(repo, gateway) -> WalletService:
    return WalletService(session=FakeSession(), gateway=gateway, repo=repo)


# ---------------------------------------------------------------------------
# Deposit
# ---------------------------------------------------------------------------

class TestDeposit:
    async def test_creates_pending_transaction_with_gateway_reference(self):
        repo = FakeWalletRepository()
        wallet = make_wallet("100.00")
        repo.add_wallet(wallet)
        service = build_service(repo, FakeGateway())

        tx = await service.deposit(wallet.user_id, DepositRequest(amount=Decimal("50.00")))

        assert tx.status == TransactionStatus.PENDING
        assert tx.type == TransactionType.DEPOSIT
        assert tx.gateway_reference == "pi_test_123"
        assert wallet.balance == Decimal("100.00")  # unchanged until webhook

    async def test_raises_when_wallet_frozen(self):
        repo = FakeWalletRepository()
        repo.add_wallet(make_wallet("100.00", status=WalletStatus.FROZEN))
        service = build_service(repo, FakeGateway())
        wallet = next(iter(repo.by_user))

        with pytest.raises(WalletFrozenError):
            await service.deposit(wallet, DepositRequest(amount=Decimal("50.00")))

    async def test_raises_when_wallet_not_found(self):
        service = build_service(FakeWalletRepository(), FakeGateway())
        with pytest.raises(WalletNotFoundError):
            await service.deposit(uuid.uuid4(), DepositRequest(amount=Decimal("50.00")))


# ---------------------------------------------------------------------------
# Withdrawal
# ---------------------------------------------------------------------------

class TestWithdraw:
    async def test_debits_balance_before_gateway_call(self):
        repo = FakeWalletRepository()
        wallet = make_wallet("100.00")
        repo.add_wallet(wallet)
        gateway = FakeGateway(watch=wallet)
        service = build_service(repo, gateway)

        tx = await service.withdraw(
            wallet.user_id, WithdrawRequest(amount=Decimal("30.00"), destination={"pix": "x"})
        )

        assert gateway.balance_at_payout == Decimal("70.00")  # reserved before payout
        assert wallet.balance == Decimal("70.00")
        assert tx.status == TransactionStatus.COMPLETED
        assert tx.gateway_reference == "po_test_123"

    async def test_raises_on_insufficient_funds(self):
        repo = FakeWalletRepository()
        wallet = make_wallet("10.00")
        repo.add_wallet(wallet)
        service = build_service(repo, FakeGateway())

        with pytest.raises(InsufficientFundsError):
            await service.withdraw(
                wallet.user_id, WithdrawRequest(amount=Decimal("50.00"), destination={"pix": "x"})
            )
        assert wallet.balance == Decimal("10.00")  # untouched

    async def test_releases_reservation_on_gateway_failure(self):
        repo = FakeWalletRepository()
        wallet = make_wallet("100.00")
        repo.add_wallet(wallet)
        service = build_service(repo, FakeGateway(payout_fails=True))

        tx = await service.withdraw(
            wallet.user_id, WithdrawRequest(amount=Decimal("40.00"), destination={"pix": "x"})
        )

        assert tx.status == TransactionStatus.FAILED
        assert wallet.balance == Decimal("100.00")  # reservation returned
        assert tx.balance_after == Decimal("100.00")


# ---------------------------------------------------------------------------
# Transfer
# ---------------------------------------------------------------------------

class TestTransfer:
    def _two_wallets(self, repo, sender_balance="100.00", recipient_balance="20.00"):
        sender = make_wallet(sender_balance)
        recipient = make_wallet(recipient_balance)
        repo.add_wallet(sender)
        repo.add_wallet(recipient, email="bob@example.com")
        return sender, recipient

    async def test_debit_and_credit_are_linked(self):
        repo = FakeWalletRepository()
        sender, recipient = self._two_wallets(repo)
        service = build_service(repo, FakeGateway())

        debit, credit = await service.transfer(
            sender.user_id,
            TransferRequest(amount=Decimal("25.00"), recipient_email="bob@example.com"),
        )

        assert debit.type == TransactionType.TRANSFER_DEBIT
        assert credit.type == TransactionType.TRANSFER_CREDIT
        assert debit.counterpart_transaction_id == credit.id
        assert credit.counterpart_transaction_id == debit.id

    async def test_total_supply_is_conserved(self):
        repo = FakeWalletRepository()
        sender, recipient = self._two_wallets(repo, "100.00", "20.00")
        before = sender.balance + recipient.balance
        service = build_service(repo, FakeGateway())

        await service.transfer(
            sender.user_id,
            TransferRequest(amount=Decimal("30.00"), recipient_email="bob@example.com"),
        )

        assert sender.balance == Decimal("70.00")
        assert recipient.balance == Decimal("50.00")
        assert sender.balance + recipient.balance == before

    async def test_raises_on_insufficient_funds(self):
        repo = FakeWalletRepository()
        sender, _ = self._two_wallets(repo, "10.00", "0.00")
        service = build_service(repo, FakeGateway())

        with pytest.raises(InsufficientFundsError):
            await service.transfer(
                sender.user_id,
                TransferRequest(amount=Decimal("50.00"), recipient_email="bob@example.com"),
            )
        assert sender.balance == Decimal("10.00")

    async def test_raises_when_recipient_not_found(self):
        repo = FakeWalletRepository()
        sender = make_wallet("100.00")
        repo.add_wallet(sender)
        service = build_service(repo, FakeGateway())

        with pytest.raises(RecipientNotFoundError):
            await service.transfer(
                sender.user_id,
                TransferRequest(amount=Decimal("10.00"), recipient_email="ghost@example.com"),
            )
