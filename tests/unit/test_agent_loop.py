import asyncio
import logging
import uuid

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

import src.agent.agent as agent_module
from src.agent.agent import ITERATION_LIMIT_MESSAGE, AgentTimeoutError, chat
from src.agent.session import ConversationSession


@tool
def echo_tool(value: str = "x") -> str:
    """Echoes the value back."""
    return f"echo:{value}"


@tool
def exploding_tool() -> str:
    """Always fails."""
    raise RuntimeError("tool blew up")


TOOLS = [echo_tool, exploding_tool]


class ScriptedLLM:
    """Returns queued AIMessages, repeating the last one once exhausted."""

    def __init__(self, responses: list[AIMessage], delay: float = 0):
        self._responses = responses
        self._delay = delay
        self.calls = 0

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        if self._delay:
            await asyncio.sleep(self._delay)
        response = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return response


@pytest.fixture
def session() -> ConversationSession:
    return ConversationSession(id=uuid.uuid4(), user_id=uuid.uuid4())


@pytest.fixture
def scripted(monkeypatch):
    def install(*responses, delay: float = 0) -> ScriptedLLM:
        llm = ScriptedLLM(list(responses), delay)
        monkeypatch.setattr(agent_module, "get_llm", lambda: llm)
        return llm

    return install


def wants(*names: str, **usage) -> AIMessage:
    calls = [
        {"name": n, "args": {}, "id": f"call_{i}", "type": "tool_call"}
        for i, n in enumerate(names or ("echo_tool",))
    ]
    return AIMessage(content="", tool_calls=calls, **usage)


def answers(text: str, **usage) -> AIMessage:
    return AIMessage(content=text, **usage)


def tokens(total: int) -> dict:
    return {"usage_metadata": {"input_tokens": 0, "output_tokens": total, "total_tokens": total}}


class TestIterationCap:
    async def test_never_ending_tool_calls_stop_at_the_cap(self, scripted, session, caplog):
        # Without a cap this is an infinite loop billing tokens every turn.
        llm = scripted(wants())

        with caplog.at_level(logging.WARNING, logger="wallet.agent"):
            result = await chat("loop forever", session, TOOLS, max_iterations=5)

        assert llm.calls == 5
        assert result.iterations == 5
        assert result.answer == ITERATION_LIMIT_MESSAGE
        assert "agent.iteration_limit" in caplog.text

    async def test_answer_before_the_cap_returns_normally(self, scripted, session):
        scripted(wants(), answers("Seu saldo é R$ 10,00"))

        result = await chat("saldo?", session, TOOLS, max_iterations=5)

        assert result.answer == "Seu saldo é R$ 10,00"
        assert result.iterations == 2

    async def test_no_tool_call_answers_in_one_iteration(self, scripted, session):
        scripted(answers("Olá!"))

        result = await chat("oi", session, TOOLS)

        assert result.answer == "Olá!"
        assert result.iterations == 1
        assert result.tools_called == []


class TestTimeout:
    async def test_slow_provider_raises_and_logs(self, scripted, session, caplog):
        scripted(answers("too late"), delay=5)

        with caplog.at_level(logging.WARNING, logger="wallet.agent"):
            with pytest.raises(AgentTimeoutError):
                await chat("demora", session, TOOLS, timeout=0.05)

        assert "agent.timeout" in caplog.text


class TestAuditTrail:
    async def test_records_and_logs_every_tool_call(self, scripted, session, caplog):
        # The audit trail is what makes abuse attributable after the fact.
        scripted(wants("echo_tool", "exploding_tool"), answers("pronto"))

        with caplog.at_level(logging.INFO, logger="wallet.agent"):
            result = await chat("q", session, TOOLS)

        assert result.tools_called == ["echo_tool", "exploding_tool"]
        assert f"user={session.user_id}" in caplog.text
        assert f"session={session.id}" in caplog.text
        assert "tool=echo_tool" in caplog.text

    async def test_failing_tool_is_captured_not_propagated(self, scripted, session):
        scripted(wants("exploding_tool"), answers("lidei com o erro"))

        result = await chat("q", session, TOOLS)

        assert result.answer == "lidei com o erro"

    async def test_unknown_tool_does_not_crash_the_turn(self, scripted, session):
        scripted(wants("no_such_tool"), answers("segui em frente"))

        result = await chat("q", session, TOOLS)

        assert result.answer == "segui em frente"
        assert result.tools_called == ["no_such_tool"]


class TestTokenAccounting:
    async def test_sums_usage_across_iterations(self, scripted, session):
        scripted(wants(**tokens(100)), answers("fim", **tokens(50)))

        result = await chat("q", session, TOOLS)

        assert result.tokens_used == 150

    async def test_missing_usage_metadata_counts_as_zero(self, scripted, session):
        scripted(answers("sem usage"))

        result = await chat("q", session, TOOLS)

        assert result.tokens_used == 0
