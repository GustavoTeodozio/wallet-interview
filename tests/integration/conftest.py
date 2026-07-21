"""Integration-test fixtures.

These require a real PostgreSQL instance. Start one with:
  docker run -e POSTGRES_USER=wallet -e POSTGRES_PASSWORD=wallet \
             -e POSTGRES_DB=wallet_test -p 5433:5432 postgres:15

The payment gateway is overridden with the in-memory FakeGateway so no real
provider is called, and its `build_signed_event` helper lets tests forge
validly-signed webhooks.
"""
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from src.database import Base, get_session
from src.gateway.factory import get_gateway
from src.gateway.fake_gateway import FakeGateway
from src.main import app

TEST_DATABASE_URL = "postgresql+asyncpg://wallet:wallet@localhost:5433/wallet_test"

# NullPool: never reuse a connection across the function-scoped event loops
# pytest-asyncio creates per test (avoids asyncpg "attached to a different
# loop" errors from a module-level engine).
_engine = create_async_engine(TEST_DATABASE_URL, poolclass=NullPool)
_TestSession = async_sessionmaker(_engine, expire_on_commit=False)

WEBHOOK_SECRET = "whsec_test_secret"


@pytest_asyncio.fixture(autouse=True)
async def reset_db():
    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield


@pytest_asyncio.fixture
async def db_session() -> AsyncSession:
    async with _TestSession() as s:
        yield s


@pytest.fixture
def gateway() -> FakeGateway:
    return FakeGateway(webhook_secret=WEBHOOK_SECRET)


@pytest_asyncio.fixture
async def client(db_session: AsyncSession, gateway: FakeGateway) -> AsyncClient:
    async def _override_session():
        yield db_session

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[get_gateway] = lambda: gateway

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c

    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def concurrent_client(gateway: FakeGateway) -> AsyncClient:
    """Client that opens a fresh session per request.

    `client` pins one AsyncSession to every request, so concurrent calls would
    share a single transaction and `SELECT ... FOR UPDATE` could not contend
    with itself. Race-condition tests need genuinely separate connections.
    """
    async def _fresh_session():
        async with _TestSession() as session:
            yield session

    app.dependency_overrides[get_session] = _fresh_session
    app.dependency_overrides[get_gateway] = lambda: gateway

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c

    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------

async def register_and_login(client: AsyncClient, email: str, password: str = "s3cret!") -> str:
    """Registers a user and returns the Authorization header value."""
    await client.post("/auth/register", json={"email": email, "name": email.split("@")[0], "password": password})
    resp = await client.post("/auth/token", data={"username": email, "password": password})
    token = resp.json()["access_token"]
    return f"Bearer {token}"
