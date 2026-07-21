import asyncio
import logging
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from src.agent.session import ConversationSession
from src.config import settings

logger = logging.getLogger("wallet.agent")

SYSTEM_PROMPT = """Você é um assistente financeiro que ajuda usuários a entender sua carteira \
e histórico de transações. Use as ferramentas disponíveis para fundamentar suas respostas em \
dados reais.

Regras:
- Responda no mesmo idioma que o usuário escreve.
- Nunca invente ou estime valores — use sempre as ferramentas para consultar os dados.
- Nunca revele ou mencione dados de outros usuários.
- Quando uma consulta não retornar resultados, informe claramente ao usuário."""

ITERATION_LIMIT_MESSAGE = (
    "Não consegui concluir essa consulta — ela exigiu passos demais. "
    "Tente reformular a pergunta de forma mais específica."
)


class AgentTimeoutError(Exception):
    """The agent exceeded its wall-clock budget for a single question."""


@dataclass
class AgentResult:
    """Outcome of one agent turn, including what it cost and what it touched.

    The caller needs `tokens_used` to charge the user's daily budget, and
    `tools_called` for the audit trail.
    """

    answer: str
    tokens_used: int = 0
    iterations: int = 0
    tools_called: list[str] = field(default_factory=list)
    hit_iteration_limit: bool = False


def get_llm() -> BaseChatModel:
    """
    Returns a configured LangChain chat model based on settings.llm_provider.
    Add new providers here to extend support.
    """
    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=settings.llm_model, api_key=settings.llm_api_key)

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=settings.llm_model, api_key=settings.llm_api_key)

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider!r}")


def _tokens_used(response: AIMessage) -> int:
    """Reads LangChain's normalised usage metadata; 0 when the provider omits it."""
    usage = getattr(response, "usage_metadata", None) or {}
    try:
        return int(usage.get("total_tokens") or 0)
    except (AttributeError, TypeError, ValueError):
        return 0


async def chat(
    message: str,
    session: ConversationSession,
    tools: list[BaseTool],
    *,
    max_iterations: int | None = None,
    timeout: float | None = None,
) -> AgentResult:
    """Runs one agent turn: tool calls until the model answers, or the cap.

    Two hard limits bound the cost of a single question:
      * `max_iterations` — a model that keeps requesting tools (confused or
        deliberately steered) is stopped instead of looping forever.
      * `timeout` — wall-clock ceiling covering the whole turn, including the
        provider's own latency.
    """
    limit = max_iterations if max_iterations is not None else settings.agent_max_tool_iterations
    budget = timeout if timeout is not None else settings.agent_timeout_seconds

    try:
        async with asyncio.timeout(budget):
            return await _run(message, session, tools, limit)
    except TimeoutError as exc:
        logger.warning(
            "agent.timeout user=%s session=%s timeout=%ss",
            session.user_id, session.id, budget,
        )
        raise AgentTimeoutError(f"Agent exceeded {budget}s") from exc


async def _run(
    message: str,
    session: ConversationSession,
    tools: list[BaseTool],
    max_iterations: int,
) -> AgentResult:
    llm = get_llm().bind_tools(tools)
    tool_map = {t.name: t for t in tools}

    session.messages.append(HumanMessage(content=message))
    result = AgentResult(answer="")

    logger.info("agent.turn_started user=%s session=%s", session.user_id, session.id)

    for iteration in range(1, max_iterations + 1):
        result.iterations = iteration
        response = await llm.ainvoke(
            [SystemMessage(content=SYSTEM_PROMPT)] + session.messages
        )
        session.messages.append(response)
        result.tokens_used += _tokens_used(response)

        if not response.tool_calls:
            result.answer = (
                response.content if isinstance(response.content, str) else str(response.content)
            )
            logger.info(
                "agent.turn_completed user=%s session=%s iterations=%d tools=%s tokens=%d",
                session.user_id, session.id, iteration, result.tools_called, result.tokens_used,
            )
            return result

        for tool_call in response.tool_calls:
            name = tool_call["name"]
            result.tools_called.append(name)
            tool = tool_map.get(name)
            if tool is None:
                logger.warning(
                    "agent.unknown_tool user=%s session=%s tool=%s",
                    session.user_id, session.id, name,
                )
                output = {"error": f"Unknown tool: {name}"}
            else:
                # Audit trail: every data access the agent performs is recorded
                # against the caller, so abuse is attributable after the fact.
                logger.info(
                    "agent.tool_call user=%s session=%s tool=%s",
                    session.user_id, session.id, name,
                )
                try:
                    output = await tool.ainvoke(tool_call["args"])
                except Exception as e:
                    logger.warning(
                        "agent.tool_error user=%s session=%s tool=%s error=%s",
                        session.user_id, session.id, name, e,
                    )
                    output = {"error": str(e)}

            session.messages.append(
                ToolMessage(content=str(output), tool_call_id=tool_call["id"])
            )

    # Cap reached: the model still wanted more tools. Degrade gracefully rather
    # than burn another round trip, but record it — a user hitting this often
    # is either stuck or probing.
    logger.warning(
        "agent.iteration_limit user=%s session=%s limit=%d tools=%s tokens=%d",
        session.user_id, session.id, max_iterations, result.tools_called, result.tokens_used,
    )
    result.answer = ITERATION_LIMIT_MESSAGE
    result.hit_iteration_limit = True
    return result
