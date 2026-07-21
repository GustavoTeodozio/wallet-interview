"""Race-condition tests for W-04 (atomic balance updates).

Every test here runs requests through `concurrent_client`, which gives each
one its own session so the row locks in `get_for_update` actually contend.
"""
import asyncio
from decimal import Decimal

from httpx import AsyncClient

from src.gateway.fake_gateway import FakeGateway
from tests.integration.conftest import register_and_login


async def fund(client: AsyncClient, gateway: FakeGateway, auth: str, amount: str) -> None:
    """Deposits and confirms it via webhook, leaving `amount` in the wallet."""
    deposit = await client.post(
        "/wallet/deposit", json={"amount": amount, "currency": "BRL"},
        headers={"Authorization": auth},
    )
    payload, signature = gateway.build_signed_event(deposit.json()["gateway_reference"])
    await client.post("/webhooks/gateway", content=payload, headers={"stripe-signature": signature})


async def balance(client: AsyncClient, auth: str) -> Decimal:
    wallet = await client.get("/wallet", headers={"Authorization": auth})
    return Decimal(str(wallet.json()["balance"]))


def withdraw(client: AsyncClient, auth: str, amount: str):
    return client.post(
        "/wallet/withdraw",
        json={"amount": amount, "destination": {"pix_key": "k"}},
        headers={"Authorization": auth},
    )


def transfer(client: AsyncClient, auth: str, to: str, amount: str):
    return client.post(
        "/wallet/transfer",
        json={"amount": amount, "recipient_email": to},
        headers={"Authorization": auth},
    )


class TestConcurrentWithdrawals:
    async def test_parallel_withdrawals_cannot_oversell_the_balance(
        self, concurrent_client, gateway
    ):
        # 100 available, ten simultaneous requests for 20 each: without row
        # locking, several would read the same balance and all succeed.
        auth = await register_and_login(concurrent_client, "race@example.com")
        await fund(concurrent_client, gateway, auth, "100.00")

        responses = await asyncio.gather(
            *(withdraw(concurrent_client, auth, "20.00") for _ in range(10))
        )

        accepted = [r for r in responses if r.status_code == 202]
        rejected = [r for r in responses if r.status_code == 422]
        assert len(accepted) == 5
        assert len(rejected) == 5
        assert await balance(concurrent_client, auth) == Decimal("0.00")

    async def test_balance_never_goes_negative_under_contention(
        self, concurrent_client, gateway
    ):
        # W-02: the CHECK constraint is the last line of defence, but the lock
        # should mean it is never reached.
        auth = await register_and_login(concurrent_client, "floor@example.com")
        await fund(concurrent_client, gateway, auth, "50.00")

        await asyncio.gather(
            *(withdraw(concurrent_client, auth, "30.00") for _ in range(6))
        )

        assert await balance(concurrent_client, auth) >= Decimal("0.00")


class TestConcurrentTransfers:
    async def test_opposing_transfers_do_not_deadlock(self, concurrent_client, gateway):
        # A→B and B→A at once. Locking the two wallet rows in a consistent
        # (id-ordered) sequence is what stops these from deadlocking —
        # TECHNICAL_SPEC §4.1.
        alice = await register_and_login(concurrent_client, "alice@race.com")
        bob = await register_and_login(concurrent_client, "bob@race.com")
        await fund(concurrent_client, gateway, alice, "100.00")
        await fund(concurrent_client, gateway, bob, "100.00")

        a_to_b, b_to_a = await asyncio.gather(
            transfer(concurrent_client, alice, "bob@race.com", "30.00"),
            transfer(concurrent_client, bob, "alice@race.com", "50.00"),
        )

        assert a_to_b.status_code == 201
        assert b_to_a.status_code == 201

    async def test_total_supply_is_conserved_across_parallel_transfers(
        self, concurrent_client, gateway
    ):
        alice = await register_and_login(concurrent_client, "supply_a@race.com")
        bob = await register_and_login(concurrent_client, "supply_b@race.com")
        await fund(concurrent_client, gateway, alice, "100.00")
        await fund(concurrent_client, gateway, bob, "100.00")

        await asyncio.gather(
            *(transfer(concurrent_client, alice, "supply_b@race.com", "10.00") for _ in range(5)),
            *(transfer(concurrent_client, bob, "supply_a@race.com", "10.00") for _ in range(5)),
        )

        total = await balance(concurrent_client, alice) + await balance(concurrent_client, bob)
        assert total == Decimal("200.00")


class TestConcurrentWebhooks:
    async def test_same_event_delivered_in_parallel_credits_once(
        self, concurrent_client, gateway
    ):
        # Gateways retry aggressively; two deliveries can overlap in flight.
        auth = await register_and_login(concurrent_client, "hook@race.com")
        deposit = await concurrent_client.post(
            "/wallet/deposit", json={"amount": "40.00", "currency": "BRL"},
            headers={"Authorization": auth},
        )
        payload, signature = gateway.build_signed_event(deposit.json()["gateway_reference"])

        await asyncio.gather(
            *(
                concurrent_client.post(
                    "/webhooks/gateway", content=payload, headers={"stripe-signature": signature}
                )
                for _ in range(5)
            )
        )

        assert await balance(concurrent_client, auth) == Decimal("40.00")
