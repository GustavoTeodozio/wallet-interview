"""H-01..H-03: listing, pagination and filtering over GET /transactions.

The agent's unit tests exercise an in-memory fake repository; these drive the
real SQL in WalletRepository.list_transactions against PostgreSQL.
"""
from decimal import Decimal

import pytest
import pytest_asyncio
from httpx import AsyncClient

from src.gateway.fake_gateway import FakeGateway
from tests.integration.conftest import register_and_login


async def deposit(client: AsyncClient, auth: str, amount: str) -> str:
    resp = await client.post(
        "/wallet/deposit", json={"amount": amount, "currency": "BRL"},
        headers={"Authorization": auth},
    )
    return resp.json()["gateway_reference"]


async def confirm(client: AsyncClient, gateway: FakeGateway, reference: str) -> None:
    payload, signature = gateway.build_signed_event(reference)
    await client.post("/webhooks/gateway", content=payload, headers={"stripe-signature": signature})


async def list_transactions(client: AsyncClient, auth: str, **params) -> dict:
    resp = await client.get("/transactions", headers={"Authorization": auth}, params=params)
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.fixture
def amounts() -> list[str]:
    return ["10.00", "20.00", "30.00", "40.00", "50.00"]


@pytest_asyncio.fixture
async def seeded(client: AsyncClient, gateway: FakeGateway, amounts):
    """Five deposits: the first three confirmed, the last two left PENDING."""
    auth = await register_and_login(client, "history@example.com")
    for i, amount in enumerate(amounts):
        reference = await deposit(client, auth, amount)
        if i < 3:
            await confirm(client, gateway, reference)
    return auth


class TestPagination:
    async def test_lists_every_transaction_with_totals(self, client, seeded):
        page = await list_transactions(client, seeded)

        assert page["total"] == 5
        assert len(page["items"]) == 5
        assert page["page"] == 1

    async def test_page_size_splits_the_result_set(self, client, seeded):
        first = await list_transactions(client, seeded, page=1, page_size=2)
        second = await list_transactions(client, seeded, page=2, page_size=2)
        third = await list_transactions(client, seeded, page=3, page_size=2)

        assert [len(p["items"]) for p in (first, second, third)] == [2, 2, 1]
        assert first["total"] == 5  # total counts all matches, not the page

    async def test_pages_do_not_overlap(self, client, seeded):
        first = await list_transactions(client, seeded, page=1, page_size=2)
        second = await list_transactions(client, seeded, page=2, page_size=2)

        ids = {t["id"] for t in first["items"]} & {t["id"] for t in second["items"]}
        assert ids == set()

    async def test_page_beyond_the_end_is_empty_not_an_error(self, client, seeded):
        page = await list_transactions(client, seeded, page=99, page_size=20)

        assert page["items"] == []
        assert page["total"] == 5

    @pytest.mark.parametrize("params", [{"page": 0}, {"page_size": 0}, {"page_size": 101}])
    async def test_invalid_pagination_is_rejected(self, client, seeded, params):
        resp = await client.get(
            "/transactions", headers={"Authorization": seeded}, params=params
        )

        assert resp.status_code == 422


class TestFilters:
    async def test_filter_by_status(self, client, seeded):
        completed = await list_transactions(client, seeded, status="COMPLETED")
        pending = await list_transactions(client, seeded, status="PENDING")

        assert completed["total"] == 3
        assert pending["total"] == 2
        assert {t["status"] for t in completed["items"]} == {"COMPLETED"}

    async def test_filter_by_type(self, client, seeded):
        deposits = await list_transactions(client, seeded, type="DEPOSIT")
        withdrawals = await list_transactions(client, seeded, type="WITHDRAWAL")

        assert deposits["total"] == 5
        assert withdrawals["total"] == 0

    async def test_filter_by_amount_range(self, client, seeded):
        page = await list_transactions(client, seeded, min_amount="20.00", max_amount="40.00")

        assert {Decimal(str(t["amount"])) for t in page["items"]} == {
            Decimal("20.00"), Decimal("30.00"), Decimal("40.00")
        }

    async def test_min_amount_alone_is_inclusive(self, client, seeded):
        page = await list_transactions(client, seeded, min_amount="30.00")

        assert page["total"] == 3  # 30, 40, 50

    async def test_filters_combine_as_conjunction(self, client, seeded):
        page = await list_transactions(client, seeded, status="COMPLETED", min_amount="20.00")

        # Confirmed deposits are 10/20/30; only 20 and 30 clear the floor.
        assert page["total"] == 2

    async def test_filter_matching_nothing_returns_an_empty_page(self, client, seeded):
        page = await list_transactions(client, seeded, min_amount="9999.00")

        assert page["items"] == []
        assert page["total"] == 0


class TestScoping:
    async def test_history_is_scoped_to_the_caller(self, client, seeded):
        # `seeded` owns five transactions; a fresh user must see none of them.
        other = await register_and_login(client, "outsider@example.com")

        page = await list_transactions(client, other)

        assert page["total"] == 0

    async def test_transaction_detail_of_another_user_is_not_readable(self, client, seeded):
        mine = (await list_transactions(client, seeded))["items"][0]["id"]
        other = await register_and_login(client, "snoop@example.com")

        resp = await client.get(f"/transactions/{mine}", headers={"Authorization": other})

        assert resp.status_code == 404

    async def test_unauthenticated_listing_is_rejected(self, client):
        assert (await client.get("/transactions")).status_code == 401
