from contextlib import asynccontextmanager

from fastapi import FastAPI

# Import model modules so their tables are registered on Base.metadata before
# create_all runs at startup.
import src.auth.models  # noqa: F401
import src.wallet.models  # noqa: F401
from src.agent.router import router as agent_router
from src.auth.router import router as auth_router
from src.database import Base, engine
from src.gateway.webhook_handler import router as webhook_router
from src.wallet.router import router as wallet_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pragmatic schema bootstrap for the challenge. A production deployment
    # would manage the schema with Alembic migrations instead (see README).
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Digital Wallet API",
        version="0.1.0",
        description="Digital Wallet with payment gateway integration and AI insights agent.",
        lifespan=lifespan,
    )

    app.include_router(auth_router, prefix="/auth", tags=["auth"])
    app.include_router(wallet_router, tags=["wallet"])
    app.include_router(webhook_router, tags=["webhooks"])
    app.include_router(agent_router, prefix="/agent", tags=["agent"])

    return app


app = create_app()
