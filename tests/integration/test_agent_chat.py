"""
Integration tests for the agent chat endpoints.

The FastAPI app is hit end to end, but the LLM is stubbed (via monkeypatching
`src.agent.agent.get_llm`) with a deterministic fake that emits a scripted tool
call and then grounds its answer in the real tool result — so the
tool-call → result → answer contract is asserted without any network.

Covers BUSINESS_SPEC A-01..A-06.
"""
from httpx import AsyncClient
from langchain_core.messages import AIMessage, ToolMessage

import src.agent.agent as agent_module
from src.gateway.fake_gateway import FakeGateway
from tests.integration.conftest import register_and_login


class FakeLLM:
    """Deterministic stand-in for a chat model with tool binding."""

    def __init__(self, tool_call: dict | None):
        self._tool_call = tool_call

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        last = messages[-1]
        if isinstance(last, ToolMessage):
            # Ground the final answer in the actual tool output.
            return AIMessage(content=f"[grounded] {last.content}")
        if self._tool_call is not None:
            return AIMessage(content="", tool_calls=[self._tool_call])
        return AIMessage(content="No tools needed.")


def patch_llm(monkeypatch, tool_call: dict | None):
    monkeypatch.setattr(agent_module, "get_llm", lambda: FakeLLM(tool_call))


def _call(name: str, args: dict | None = None) -> dict:
    return {"name": name, "args": args or {}, "id": "call_1", "type": "tool_call"}


async def _completed_deposit(client, auth, gateway: FakeGateway, amount: str):
    resp = await client.post(
        "/wallet/deposit", json={"amount": amount, "currency": "BRL"},
        headers={"Authorization": auth},
    )
    payload, signature = gateway.build_signed_event(resp.json()["gateway_reference"])
    await client.post("/webhooks/gateway", content=payload, headers={"stripe-signature": signature})


class TestAgentChat:
    async def test_chat_requires_authentication(self, client: AsyncClient):
        resp = await client.post("/agent/chat", json={"message": "hi"})
        assert resp.status_code == 401

    async def test_chat_answers_grounded_in_tool_results(self, client, gateway, monkeypatch):
        auth = await register_and_login(client, "alice@example.com")
        await _completed_deposit(client, auth, gateway, "100.00")
        patch_llm(monkeypatch, _call("get_wallet_summary"))

        resp = await client.post(
            "/agent/chat", json={"message": "Qual meu saldo?"}, headers={"Authorization": auth}
        )
        assert resp.status_code == 200
        # The answer must reflect the real tool result, not a hallucination.
        assert "100.00" in resp.json()["answer"]

    async def test_multi_turn_history_is_preserved(self, client, gateway, monkeypatch):
        auth = await register_and_login(client, "bob@example.com")
        patch_llm(monkeypatch, _call("get_wallet_summary"))

        first = await client.post(
            "/agent/chat", json={"message": "Oi"}, headers={"Authorization": auth}
        )
        session_id = first.json()["session_id"]
        second = await client.post(
            "/agent/chat",
            json={"message": "E agora?", "session_id": session_id},
            headers={"Authorization": auth},
        )
        assert second.json()["session_id"] == session_id

        history = await client.get(f"/agent/sessions/{session_id}", headers={"Authorization": auth})
        human_msgs = [m for m in history.json()["messages"] if m["role"] == "human"]
        assert len(human_msgs) == 2  # both turns retained in the same session

    async def test_tool_calls_are_scoped_to_the_caller(self, client, gateway, monkeypatch):
        # User B has a distinctive balance; user A must never see it via the agent.
        auth_b = await register_and_login(client, "bderson@example.com")
        await _completed_deposit(client, auth_b, gateway, "12345.00")

        auth_a = await register_and_login(client, "aderson@example.com")
        patch_llm(monkeypatch, _call("list_transactions"))
        resp = await client.post(
            "/agent/chat", json={"message": "Liste minhas transações"}, headers={"Authorization": auth_a}
        )
        assert "12345" not in resp.json()["answer"]

    async def test_handles_empty_result_gracefully(self, client, monkeypatch):
        auth = await register_and_login(client, "empty@example.com")
        patch_llm(monkeypatch, _call("list_transactions"))
        resp = await client.post(
            "/agent/chat", json={"message": "Meus depósitos?"}, headers={"Authorization": auth}
        )
        assert resp.status_code == 200
        assert "'total': 0" in resp.json()["answer"]


class TestSessionHistory:
    async def test_get_session_returns_conversation_history(self, client, monkeypatch):
        auth = await register_and_login(client, "hist@example.com")
        patch_llm(monkeypatch, None)  # answer directly, no tools
        chat = await client.post(
            "/agent/chat", json={"message": "Olá agente"}, headers={"Authorization": auth}
        )
        session_id = chat.json()["session_id"]

        history = await client.get(f"/agent/sessions/{session_id}", headers={"Authorization": auth})
        assert history.status_code == 200
        contents = [m["content"] for m in history.json()["messages"]]
        assert "Olá agente" in contents

    async def test_cannot_read_another_users_session(self, client, monkeypatch):
        auth_a = await register_and_login(client, "owner@example.com")
        patch_llm(monkeypatch, None)
        chat = await client.post(
            "/agent/chat", json={"message": "mine"}, headers={"Authorization": auth_a}
        )
        session_id = chat.json()["session_id"]

        auth_b = await register_and_login(client, "intruder@example.com")
        resp = await client.get(f"/agent/sessions/{session_id}", headers={"Authorization": auth_b})
        assert resp.status_code == 404
