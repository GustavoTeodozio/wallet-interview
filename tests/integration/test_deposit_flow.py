"""
Integration tests for the deposit → webhook → balance flow.

These hit a real PostgreSQL instance (managed by conftest.py). The gateway is
the in-memory FakeGateway, so no real payment provider is called.
"""
from decimal import Decimal

import pytest
from httpx import AsyncClient
from sqlalchemy.exc import IntegrityError

from src.gateway.fake_gateway import FakeGateway
from tests.integration.conftest import register_and_login


async def _deposit(client: AsyncClient, auth: str, amount: str) -> dict:
    resp = await client.post(
        "/wallet/deposit",
        json={"amount": amount, "currency": "BRL"},
        headers={"Authorization": auth},
    )
    assert resp.status_code == 202, resp.text
    return resp.json()


class TestDepositWebhookFlow:
    async def test_webhook_credits_balance_on_payment_success(self, client: AsyncClient, gateway: FakeGateway):
        auth = await register_and_login(client, "alice@example.com")
        deposit = await _deposit(client, auth, "100.00")
        assert deposit["status"] == "PENDING"

        payload, signature = gateway.build_signed_event(deposit["gateway_reference"])
        resp = await client.post(
            "/webhooks/gateway", content=payload, headers={"stripe-signature": signature}
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "processed"

        wallet = (await client.get("/wallet", headers={"Authorization": auth})).json()
        assert Decimal(str(wallet["balance"])) == Decimal("100.00")

        txs = (await client.get("/transactions", headers={"Authorization": auth})).json()
        assert txs["items"][0]["status"] == "COMPLETED"

    async def test_webhook_is_idempotent(self, client: AsyncClient, gateway: FakeGateway):
        auth = await register_and_login(client, "bob@example.com")
        deposit = await _deposit(client, auth, "75.00")
        payload, signature = gateway.build_signed_event(deposit["gateway_reference"])

        first = await client.post("/webhooks/gateway", content=payload, headers={"stripe-signature": signature})
        second = await client.post("/webhooks/gateway", content=payload, headers={"stripe-signature": signature})
        assert first.json()["status"] == "processed"
        assert second.json()["status"] == "already_processed"

        wallet = (await client.get("/wallet", headers={"Authorization": auth})).json()
        assert Decimal(str(wallet["balance"])) == Decimal("75.00")  # credited exactly once

    async def test_duplicate_gateway_reference_is_rejected(self, client: AsyncClient, db_session):
        # The gateway_reference column has a UNIQUE constraint: two transactions
        # resolving to the same reference must fail at the database level.
        from src.wallet.models import TransactionStatus, TransactionType
        from src.wallet.repository import WalletRepository

        auth = await register_and_login(client, "carol@example.com")
        wallet = (await client.get("/wallet", headers={"Authorization": auth})).json()
        wallet_id = wallet["id"]

        repo = WalletRepository(db_session)
        await repo.create_transaction(
            wallet_id=wallet_id, type=TransactionType.DEPOSIT, amount=Decimal("10.00"),
            balance_before=Decimal("0"), balance_after=Decimal("0"),
            status=TransactionStatus.PENDING, gateway_reference="dup_ref_1",
        )
        # create_transaction flushes, so the UNIQUE violation surfaces here.
        with pytest.raises(IntegrityError):
            await repo.create_transaction(
                wallet_id=wallet_id, type=TransactionType.DEPOSIT, amount=Decimal("20.00"),
                balance_before=Decimal("0"), balance_after=Decimal("0"),
                status=TransactionStatus.PENDING, gateway_reference="dup_ref_1",
            )
        await db_session.rollback()

    async def test_webhook_rejects_invalid_signature(self, client: AsyncClient, gateway: FakeGateway):
        auth = await register_and_login(client, "dave@example.com")
        deposit = await _deposit(client, auth, "50.00")
        payload, _ = gateway.build_signed_event(deposit["gateway_reference"])

        resp = await client.post(
            "/webhooks/gateway", content=payload, headers={"stripe-signature": "t=1,v1=deadbeef"}
        )
        assert resp.status_code == 400


class TestFailedDeposit:
    """D-04: a failed payment marks the transaction FAILED and never moves money."""

    async def test_failed_payment_leaves_balance_untouched(
        self, client: AsyncClient, gateway: FakeGateway
    ):
        auth = await register_and_login(client, "erin@example.com")
        deposit = await _deposit(client, auth, "80.00")
        payload, signature = gateway.build_signed_event(
            deposit["gateway_reference"], succeeded=False
        )

        resp = await client.post(
            "/webhooks/gateway", content=payload, headers={"stripe-signature": signature}
        )

        assert resp.status_code == 200
        wallet = (await client.get("/wallet", headers={"Authorization": auth})).json()
        assert Decimal(str(wallet["balance"])) == Decimal("0.00")
        txs = (await client.get("/transactions", headers={"Authorization": auth})).json()
        assert txs["items"][0]["status"] == "FAILED"

    async def test_success_after_failure_is_ignored(
        self, client: AsyncClient, gateway: FakeGateway
    ):
        # FAILED is terminal: a late success event must not resurrect the credit.
        auth = await register_and_login(client, "frank@example.com")
        deposit = await _deposit(client, auth, "60.00")
        failed, sig_failed = gateway.build_signed_event(
            deposit["gateway_reference"], succeeded=False
        )
        await client.post(
            "/webhooks/gateway", content=failed, headers={"stripe-signature": sig_failed}
        )

        succeeded, sig_ok = gateway.build_signed_event(deposit["gateway_reference"])
        resp = await client.post(
            "/webhooks/gateway", content=succeeded, headers={"stripe-signature": sig_ok}
        )

        assert resp.json()["status"] == "already_processed"
        wallet = (await client.get("/wallet", headers={"Authorization": auth})).json()
        assert Decimal(str(wallet["balance"])) == Decimal("0.00")

    async def test_unknown_gateway_reference_is_ignored(
        self, client: AsyncClient, gateway: FakeGateway
    ):
        payload, signature = gateway.build_signed_event("pi_never_seen")

        resp = await client.post(
            "/webhooks/gateway", content=payload, headers={"stripe-signature": signature}
        )

        assert resp.status_code == 200
        assert resp.json()["status"] == "ignored"
