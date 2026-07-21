"""End-to-end tests for withdrawal (S-01..S-04) and transfer (T-01..T-05).

The service layer is unit-tested with fakes; these drive the real HTTP routes
against PostgreSQL, so status codes, schema shapes and persistence are covered.
"""
from decimal import Decimal

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from src.auth.models import User
from src.gateway.fake_gateway import FakeGateway
from src.wallet.models import Wallet, WalletStatus
from tests.integration.conftest import register_and_login


async def fund(client: AsyncClient, gateway: FakeGateway, auth: str, amount: str) -> None:
    deposit = await client.post(
        "/wallet/deposit", json={"amount": amount, "currency": "BRL"},
        headers={"Authorization": auth},
    )
    payload, signature = gateway.build_signed_event(deposit.json()["gateway_reference"])
    await client.post("/webhooks/gateway", content=payload, headers={"stripe-signature": signature})


async def balance(client: AsyncClient, auth: str) -> Decimal:
    resp = await client.get("/wallet", headers={"Authorization": auth})
    return Decimal(str(resp.json()["balance"]))


class TestWithdraw:
    async def test_successful_withdrawal_debits_the_wallet(self, client, gateway):
        auth = await register_and_login(client, "w1@example.com")
        await fund(client, gateway, auth, "100.00")

        resp = await client.post(
            "/wallet/withdraw",
            json={"amount": "30.00", "destination": {"pix_key": "k"}},
            headers={"Authorization": auth},
        )

        assert resp.status_code == 202
        assert resp.json()["type"] == "WITHDRAWAL"
        assert await balance(client, auth) == Decimal("70.00")

    async def test_withdrawal_above_balance_is_rejected(self, client, gateway):
        auth = await register_and_login(client, "w2@example.com")
        await fund(client, gateway, auth, "20.00")

        resp = await client.post(
            "/wallet/withdraw",
            json={"amount": "50.00", "destination": {"pix_key": "k"}},
            headers={"Authorization": auth},
        )

        assert resp.status_code == 422
        assert await balance(client, auth) == Decimal("20.00")

    @pytest.mark.parametrize("amount,email", [("0", "zero@example.com"), ("-10.00", "neg@example.com")])
    async def test_non_positive_amounts_are_rejected_by_validation(self, client, amount, email):
        auth = await register_and_login(client, email)

        resp = await client.post(
            "/wallet/withdraw",
            json={"amount": amount, "destination": {"pix_key": "k"}},
            headers={"Authorization": auth},
        )

        assert resp.status_code == 422


class TestTransfer:
    async def test_transfer_moves_funds_and_links_both_sides(self, client, gateway):
        sender = await register_and_login(client, "sender@example.com")
        await register_and_login(client, "recipient@example.com")
        await fund(client, gateway, sender, "100.00")

        resp = await client.post(
            "/wallet/transfer",
            json={"amount": "40.00", "recipient_email": "recipient@example.com"},
            headers={"Authorization": sender},
        )

        assert resp.status_code == 201
        debit = resp.json()
        assert debit["type"] == "TRANSFER_DEBIT"
        assert debit["counterpart_transaction_id"] is not None
        assert await balance(client, sender) == Decimal("60.00")

    async def test_recipient_receives_a_linked_credit(self, client, gateway):
        sender = await register_and_login(client, "s2@example.com")
        recipient = await register_and_login(client, "r2@example.com")
        await fund(client, gateway, sender, "100.00")

        await client.post(
            "/wallet/transfer",
            json={"amount": "25.00", "recipient_email": "r2@example.com"},
            headers={"Authorization": sender},
        )

        assert await balance(client, recipient) == Decimal("25.00")
        txs = (await client.get("/transactions", headers={"Authorization": recipient})).json()
        assert txs["items"][0]["type"] == "TRANSFER_CREDIT"

    async def test_transfer_to_self_is_rejected(self, client, gateway):
        auth = await register_and_login(client, "self@example.com")
        await fund(client, gateway, auth, "50.00")

        resp = await client.post(
            "/wallet/transfer",
            json={"amount": "10.00", "recipient_email": "self@example.com"},
            headers={"Authorization": auth},
        )

        assert resp.status_code == 400
        assert await balance(client, auth) == Decimal("50.00")

    async def test_unknown_recipient_is_rejected(self, client, gateway):
        auth = await register_and_login(client, "s3@example.com")
        await fund(client, gateway, auth, "50.00")

        resp = await client.post(
            "/wallet/transfer",
            json={"amount": "10.00", "recipient_email": "ghost@example.com"},
            headers={"Authorization": auth},
        )

        assert resp.status_code == 404

    async def test_transfer_above_balance_is_rejected(self, client, gateway):
        sender = await register_and_login(client, "s4@example.com")
        await register_and_login(client, "r4@example.com")
        await fund(client, gateway, sender, "10.00")

        resp = await client.post(
            "/wallet/transfer",
            json={"amount": "80.00", "recipient_email": "r4@example.com"},
            headers={"Authorization": sender},
        )

        assert resp.status_code == 422


class TestFrozenWallet:
    """W-03: a frozen wallet accepts no movement in either direction."""

    async def _freeze(self, db_session, email: str) -> None:
        wallet = await db_session.scalar(
            select(Wallet).join(User, User.id == Wallet.user_id).where(User.email == email)
        )
        wallet.status = WalletStatus.FROZEN
        await db_session.commit()

    async def test_frozen_wallet_rejects_deposit(self, client, db_session):
        auth = await register_and_login(client, "frozen@example.com")
        await self._freeze(db_session, "frozen@example.com")

        resp = await client.post(
            "/wallet/deposit", json={"amount": "10.00", "currency": "BRL"},
            headers={"Authorization": auth},
        )

        assert resp.status_code == 409

    async def test_frozen_wallet_rejects_withdrawal(self, client, db_session):
        auth = await register_and_login(client, "frozen2@example.com")
        await self._freeze(db_session, "frozen2@example.com")

        resp = await client.post(
            "/wallet/withdraw",
            json={"amount": "10.00", "destination": {"pix_key": "k"}},
            headers={"Authorization": auth},
        )

        assert resp.status_code == 409
