
import uuid
from datetime import datetime
from decimal import Decimal

import pytest

from src.agent.tools import build_tools
from src.wallet.models import (
    Transaction,
    TransactionStatus,
    TransactionType,
    Wallet,
    WalletStatus,
)

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def make_wallet(user_id, balance="0", *, status=WalletStatus.ACTIVE) -> Wallet:
    w = Wallet()
    w.id = uuid.uuid4()
    w.user_id = user_id
    w.balance = Decimal(balance)
    w.currency = "BRL"
    w.status = status.value
    w.updated_at = datetime(2026, 1, 1, 12, 0, 0)
    return w


def make_tx(wallet_id, tx_type, amount, *, status=TransactionStatus.COMPLETED, day=1) -> Transaction:
    tx = Transaction()
    tx.id = uuid.uuid4()
    tx.wallet_id = wallet_id
    tx.type = tx_type.value
    tx.amount = Decimal(amount)
    tx.status = status.value
    tx.balance_before = Decimal("0")
    tx.balance_after = Decimal("0")
    tx.description = None
    tx.counterpart_transaction_id = None
    tx.gateway_reference = None
    tx.created_at = datetime(2026, 1, day, 12, 0, 0)
    return tx


class FakeWalletRepository:
    """In-memory repository seeded with two users so scoping can be verified."""

    def __init__(self):
        self.wallets: dict[uuid.UUID, Wallet] = {}  # by user_id
        self.transactions: list[Transaction] = []

    def add_wallet(self, wallet: Wallet):
        self.wallets[wallet.user_id] = wallet

    def add_tx(self, tx: Transaction):
        self.transactions.append(tx)

    async def get_by_user_id(self, user_id):
        return self.wallets.get(user_id)

    def _filter(self, wallet_id, type=None, status=None, start_date=None, end_date=None):
        out = []
        for tx in self.transactions:
            if tx.wallet_id != wallet_id:
                continue
            if type is not None and tx.type != type:
                continue
            if status is not None and tx.status != status:
                continue
            if start_date is not None and tx.created_at < start_date:
                continue
            if end_date is not None and tx.created_at > end_date:
                continue
            out.append(tx)
        return out

    async def list_transactions(self, wallet_id, *, page=1, page_size=20, type=None,
                                status=None, start_date=None, end_date=None,
                                min_amount=None, max_amount=None):
        rows = sorted(self._filter(wallet_id, type, status, start_date, end_date),
                      key=lambda t: t.created_at, reverse=True)
        start = (page - 1) * page_size
        return rows[start:start + page_size], len(rows)

    async def aggregate(self, wallet_id, *, operation, type=None, status=None,
                        start_date=None, end_date=None):
        rows = self._filter(wallet_id, type, status, start_date, end_date)
        amounts = [t.amount for t in rows]
        op = operation.upper()
        if op == "COUNT":
            return len(amounts)
        if op == "SUM":
            return sum(amounts, Decimal("0"))
        if not amounts:
            return None
        if op == "AVG":
            return sum(amounts, Decimal("0")) / len(amounts)
        if op == "MAX":
            return max(amounts)
        if op == "MIN":
            return min(amounts)
        raise ValueError(f"Unsupported aggregation operation: {operation!r}")

    async def get_top_transactions(self, wallet_id, *, n=5, order="largest", type=None,
                                   start_date=None, end_date=None):
        rows = self._filter(wallet_id, type, None, start_date, end_date)
        rows.sort(key=lambda t: t.amount, reverse=(order != "smallest"))
        return rows[:n]

    async def get_transaction(self, tx_id, wallet_id):
        for tx in self.transactions:
            if tx.id == tx_id and tx.wallet_id == wallet_id:
                return tx
        return None


@pytest.fixture
def seeded():
    """User A (with data) + User B (whose data must stay hidden)."""
    repo = FakeWalletRepository()
    user_a, user_b = uuid.uuid4(), uuid.uuid4()
    wallet_a = make_wallet(user_a, "500.00")
    wallet_b = make_wallet(user_b, "999.00")
    repo.add_wallet(wallet_a)
    repo.add_wallet(wallet_b)

    repo.add_tx(make_tx(wallet_a.id, TransactionType.DEPOSIT, "300.00", day=1))
    repo.add_tx(make_tx(wallet_a.id, TransactionType.WITHDRAWAL, "50.00", day=2))
    repo.add_tx(make_tx(wallet_a.id, TransactionType.WITHDRAWAL, "150.00", day=3))
    b_tx = make_tx(wallet_b.id, TransactionType.WITHDRAWAL, "9999.00", day=1)
    repo.add_tx(b_tx)

    tools = {t.name: t for t in build_tools(repo, user_a)}
    return repo, tools, wallet_a, wallet_b, b_tx


# ---------------------------------------------------------------------------
# get_wallet_summary
# ---------------------------------------------------------------------------

class TestGetWalletSummary:
    async def test_returns_balance_status_and_currency_for_the_user(self, seeded):
        _, tools, wallet_a, _, _ = seeded
        result = await tools["get_wallet_summary"].ainvoke({})
        assert result["balance"] == "500.00"
        assert result["status"] == WalletStatus.ACTIVE.value
        assert result["currency"] == "BRL"

    async def test_handles_user_without_wallet(self):
        repo = FakeWalletRepository()
        tools = {t.name: t for t in build_tools(repo, uuid.uuid4())}
        result = await tools["get_wallet_summary"].ainvoke({})
        assert result["error"] == "no_wallet"


# ---------------------------------------------------------------------------
# list_transactions
# ---------------------------------------------------------------------------

class TestListTransactions:
    async def test_only_returns_transactions_for_the_scoped_user(self, seeded):
        _, tools, wallet_a, _, b_tx = seeded
        result = await tools["list_transactions"].ainvoke({})
        ids = {item["id"] for item in result["items"]}
        assert str(b_tx.id) not in ids
        assert result["total"] == 3  # only user A's three transactions

    async def test_applies_type_and_status_filters(self, seeded):
        _, tools, _, _, _ = seeded
        result = await tools["list_transactions"].ainvoke({"type": "WITHDRAWAL"})
        assert result["total"] == 2
        assert all(item["type"] == "WITHDRAWAL" for item in result["items"])

    async def test_returns_empty_result_when_nothing_matches(self, seeded):
        _, tools, _, _, _ = seeded
        result = await tools["list_transactions"].ainvoke({"status": "REVERSED"})
        assert result["total"] == 0
        assert result["items"] == []


# ---------------------------------------------------------------------------
# aggregate_transactions
# ---------------------------------------------------------------------------

class TestAggregateTransactions:
    async def test_sum_over_withdrawals(self, seeded):
        _, tools, _, _, _ = seeded
        result = await tools["aggregate_transactions"].ainvoke(
            {"operation": "SUM", "type": "WITHDRAWAL"}
        )
        assert result["value"] == "200.00"  # 50 + 150

    async def test_count_and_avg(self, seeded):
        _, tools, _, _, _ = seeded
        count = await tools["aggregate_transactions"].ainvoke(
            {"operation": "COUNT", "type": "WITHDRAWAL"}
        )
        avg = await tools["aggregate_transactions"].ainvoke(
            {"operation": "AVG", "type": "WITHDRAWAL"}
        )
        assert count["value"] == "2"
        assert Decimal(avg["value"]) == Decimal("100.00")

    async def test_aggregation_is_scoped_to_user(self, seeded):
        _, tools, _, _, _ = seeded
        # User B has a 9999 withdrawal; it must not leak into A's SUM.
        result = await tools["aggregate_transactions"].ainvoke(
            {"operation": "SUM", "type": "WITHDRAWAL"}
        )
        assert Decimal(result["value"]) == Decimal("200.00")


# ---------------------------------------------------------------------------
# get_top_transactions
# ---------------------------------------------------------------------------

class TestGetTopTransactions:
    async def test_returns_n_largest(self, seeded):
        _, tools, _, _, _ = seeded
        result = await tools["get_top_transactions"].ainvoke({"n": 1, "order": "largest"})
        assert result["items"][0]["amount"] == "300.00"

    async def test_returns_n_smallest(self, seeded):
        _, tools, _, _, _ = seeded
        result = await tools["get_top_transactions"].ainvoke({"n": 1, "order": "smallest"})
        assert result["items"][0]["amount"] == "50.00"


# ---------------------------------------------------------------------------
# get_transaction_detail
# ---------------------------------------------------------------------------

class TestGetTransactionDetail:
    async def test_returns_detail_for_owned_transaction(self, seeded):
        repo, tools, wallet_a, _, _ = seeded
        owned = next(t for t in repo.transactions if t.wallet_id == wallet_a.id)
        result = await tools["get_transaction_detail"].ainvoke({"transaction_id": str(owned.id)})
        assert result["id"] == str(owned.id)

    async def test_refuses_transaction_belonging_to_another_user(self, seeded):
        _, tools, _, _, b_tx = seeded
        result = await tools["get_transaction_detail"].ainvoke({"transaction_id": str(b_tx.id)})
        assert result["error"] == "not_found"  # B's transaction id must not leak data
