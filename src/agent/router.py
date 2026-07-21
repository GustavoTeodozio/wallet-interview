import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent.agent import AgentTimeoutError, chat
from src.agent.session import session_store
from src.agent.tools import build_tools
from src.auth.models import User
from src.auth.service import get_current_user
from src.database import get_session
from src.wallet.repository import WalletRepository

router = APIRouter()


class ChatRequest(BaseModel):
    message: str
    session_id: uuid.UUID | None = None


class ChatResponse(BaseModel):
    session_id: uuid.UUID
    answer: str


class SessionResponse(BaseModel):
    session_id: uuid.UUID
    messages: list[dict]


@router.post("/chat", response_model=ChatResponse)
async def agent_chat(
    body: ChatRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    conversation = session_store.get_or_create(body.session_id, user.id)
    repo = WalletRepository(session)
    tools = build_tools(repo, user.id)

    try:
        result = await chat(body.message, conversation, tools)
    except AgentTimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="The assistant took too long to respond. Please try again.",
        )

    return ChatResponse(session_id=conversation.id, answer=result.answer)


@router.get("/sessions/{session_id}", response_model=SessionResponse)
async def get_session_history(
    session_id: uuid.UUID,
    user: User = Depends(get_current_user),
):
    conversation = session_store.get(session_id)
    if conversation is None or conversation.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")

    messages = [
        {"role": m.type, "content": m.content if isinstance(m.content, str) else str(m.content)}
        for m in conversation.messages
    ]
    return SessionResponse(session_id=conversation.id, messages=messages)
