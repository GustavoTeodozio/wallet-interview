import uuid
from datetime import datetime
from decimal import Decimal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from src.auth.models import User
from src.auth.service import get_current_user
from src.database import get_session
from src.gateway.base import GatewayError, PaymentGateway
from src.gateway.factory import get_gateway
from src.wallet.models import TransactionStatus, TransactionType
from src.wallet.schemas import (
    DepositRequest,
    TransactionListResponse,
    TransactionResponse,
    TransferRequest,
    WalletResponse,
    WithdrawRequest,
)
from src.wallet.service import (
    InsufficientFundsError,
    InvalidTransferError,
    RecipientNotFoundError,
    WalletFrozenError,
    WalletNotFoundError,
    WalletService,
)

router = APIRouter()


def get_wallet_service(
    session: AsyncSession = Depends(get_session),
    gateway: PaymentGateway = Depends(get_gateway),
) -> WalletService:
    return WalletService(session, gateway)


@router.get("/wallet", response_model=WalletResponse)
async def get_wallet(
    user: User = Depends(get_current_user),
    service: WalletService = Depends(get_wallet_service),
):
    try:
        return await service.get_wallet(user.id)
    except WalletNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Wallet not found")


@router.post("/wallet/deposit", response_model=TransactionResponse, status_code=status.HTTP_202_ACCEPTED)
async def deposit(
    body: DepositRequest,
    user: User = Depends(get_current_user),
    service: WalletService = Depends(get_wallet_service),
):
    try:
        return await service.deposit(user.id, body)
    except WalletNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Wallet not found")
    except WalletFrozenError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    except GatewayError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))


@router.post("/wallet/withdraw", response_model=TransactionResponse, status_code=status.HTTP_202_ACCEPTED)
async def withdraw(
    body: WithdrawRequest,
    user: User = Depends(get_current_user),
    service: WalletService = Depends(get_wallet_service),
):
    try:
        return await service.withdraw(user.id, body)
    except WalletNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Wallet not found")
    except WalletFrozenError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    except InsufficientFundsError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))


@router.post("/wallet/transfer", response_model=TransactionResponse, status_code=status.HTTP_201_CREATED)
async def transfer(
    body: TransferRequest,
    user: User = Depends(get_current_user),
    service: WalletService = Depends(get_wallet_service),
):
    try:
        debit, _credit = await service.transfer(user.id, body)
        return debit
    except WalletNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Wallet not found")
    except RecipientNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Recipient not found")
    except InvalidTransferError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except WalletFrozenError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    except InsufficientFundsError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))


@router.get("/transactions", response_model=TransactionListResponse)
async def list_transactions(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    type: TransactionType | None = None,
    status_filter: TransactionStatus | None = Query(default=None, alias="status"),
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    min_amount: Decimal | None = Query(default=None, ge=0),
    max_amount: Decimal | None = Query(default=None, ge=0),
    user: User = Depends(get_current_user),
    service: WalletService = Depends(get_wallet_service),
):
    wallet = await service.get_wallet(user.id)
    items, total = await service.repo.list_transactions(
        wallet.id,
        page=page,
        page_size=page_size,
        type=type,
        status=status_filter,
        start_date=start_date,
        end_date=end_date,
        min_amount=min_amount,
        max_amount=max_amount,
    )
    return TransactionListResponse(
        items=items, total=total, page=page, page_size=page_size
    )


@router.get("/transactions/{transaction_id}", response_model=TransactionResponse)
async def get_transaction(
    transaction_id: uuid.UUID,
    user: User = Depends(get_current_user),
    service: WalletService = Depends(get_wallet_service),
):
    wallet = await service.get_wallet(user.id)
    tx = await service.repo.get_transaction(transaction_id, wallet.id)
    if tx is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transaction not found")
    return tx
