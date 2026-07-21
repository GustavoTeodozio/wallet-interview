import uuid
from datetime import datetime
from typing import Optional

from langchain_core.tools import BaseTool, tool

from src.wallet.models import Transaction, Wallet
from src.wallet.repository import WalletRepository

_NO_WALLET = {"error": "no_wallet", "message": "This user has no wallet."}


def _parse_date(value: str | None, *, end_of_day: bool = False) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    # A bare date used as an upper bound should include the whole day.
    if end_of_day and dt.hour == 0 and dt.minute == 0 and dt.second == 0:
        dt = dt.replace(hour=23, minute=59, second=59)
    return dt


def _serialize_wallet(wallet: Wallet) -> dict:
    return {
        "wallet_id": str(wallet.id),
        "balance": str(wallet.balance),
        "currency": wallet.currency,
        "status": wallet.status,
        "updated_at": wallet.updated_at.isoformat() if wallet.updated_at else None,
    }


def _serialize_tx(tx: Transaction) -> dict:
    return {
        "id": str(tx.id),
        "type": tx.type,
        "amount": str(tx.amount),
        "status": tx.status,
        "description": tx.description,
        "counterpart_transaction_id": (
            str(tx.counterpart_transaction_id) if tx.counterpart_transaction_id else None
        ),
        "gateway_reference": tx.gateway_reference,
        "created_at": tx.created_at.isoformat() if tx.created_at else None,
    }


def build_tools(repo: WalletRepository, user_id: uuid.UUID) -> list[BaseTool]:
    """Returns LangChain tools scoped to a single user.

    Every tool resolves the wallet from `user_id` and filters exclusively by
    that wallet's id, so a tool can never read another user's data (A-04).
    """

    async def _wallet() -> Wallet | None:
        return await repo.get_by_user_id(user_id)

    @tool
    async def get_wallet_summary() -> dict:
        """Returns the current wallet balance, status, currency and last update time."""
        wallet = await _wallet()
        if wallet is None:
            return _NO_WALLET
        return _serialize_wallet(wallet)

    @tool
    async def list_transactions(
        type: Optional[str] = None,
        status: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 20,
    ) -> dict:
        """
        Returns a paginated list of the user's transactions (most recent first).
        type: DEPOSIT | WITHDRAWAL | TRANSFER_DEBIT | TRANSFER_CREDIT
        status: PENDING | COMPLETED | FAILED | REVERSED
        start_date / end_date: ISO 8601 dates (e.g. '2026-01-01').
        """
        wallet = await _wallet()
        if wallet is None:
            return _NO_WALLET
        items, total = await repo.list_transactions(
            wallet.id,
            page=1,
            page_size=max(1, min(limit, 100)),
            type=type,
            status=status,
            start_date=_parse_date(start_date),
            end_date=_parse_date(end_date, end_of_day=True),
        )
        return {"total": total, "items": [_serialize_tx(t) for t in items]}

    @tool
    async def aggregate_transactions(
        operation: str,
        type: Optional[str] = None,
        status: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> dict:
        """
        Computes an aggregation over the user's transactions.
        operation: SUM | AVG | COUNT | MAX | MIN
        Optional filters: type, status, start_date, end_date.
        """
        wallet = await _wallet()
        if wallet is None:
            return _NO_WALLET
        try:
            value = await repo.aggregate(
                wallet.id,
                operation=operation,
                type=type,
                status=status,
                start_date=_parse_date(start_date),
                end_date=_parse_date(end_date, end_of_day=True),
            )
        except ValueError as exc:
            return {"error": "invalid_operation", "message": str(exc)}
        return {
            "operation": operation.upper(),
            "value": str(value) if value is not None else None,
        }

    @tool
    async def get_top_transactions(
        n: int = 5,
        order: str = "largest",
        type: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> dict:
        """
        Returns the N largest or smallest transactions by amount.
        order: 'largest' | 'smallest'.
        """
        wallet = await _wallet()
        if wallet is None:
            return _NO_WALLET
        items = await repo.get_top_transactions(
            wallet.id,
            n=max(1, min(n, 50)),
            order=order,
            type=type,
            start_date=_parse_date(start_date),
            end_date=_parse_date(end_date, end_of_day=True),
        )
        return {"items": [_serialize_tx(t) for t in items]}

    @tool
    async def get_transaction_detail(transaction_id: str) -> dict:
        """Returns full details of one of the user's transactions by its UUID."""
        wallet = await _wallet()
        if wallet is None:
            return _NO_WALLET
        try:
            tx_id = uuid.UUID(transaction_id)
        except (ValueError, AttributeError):
            return {"error": "invalid_id", "message": "transaction_id must be a UUID."}
        # Scoped by wallet id — another user's transaction resolves to None.
        tx = await repo.get_transaction(tx_id, wallet.id)
        if tx is None:
            return {"error": "not_found", "message": "No such transaction for this user."}
        return _serialize_tx(tx)

    return [
        get_wallet_summary,
        list_transactions,
        aggregate_transactions,
        get_top_transactions,
        get_transaction_detail,
    ]
