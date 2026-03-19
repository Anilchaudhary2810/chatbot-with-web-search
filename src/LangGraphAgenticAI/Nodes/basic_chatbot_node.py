import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool

from src.LangGraphAgenticAI.state.chat_state import ChatState


DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "If live web search context is provided, use it and cite source links in your answer. "
    "When discussing current events or latest news, avoid stale knowledge and prioritize provided web results."
)


def _needs_web_search(prompt: str) -> bool:
    keywords = ("latest", "current", "recent", "today", "news", "up-to-date", "real-time")
    lowered = prompt.lower()
    return any(keyword in lowered for keyword in keywords)


def _latest_user_prompt(messages: list[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def _format_tavily_result(search_result: Any) -> str:
    if isinstance(search_result, str):
        return search_result

    if isinstance(search_result, dict):
        answer = search_result.get("answer")
        results = search_result.get("results", [])
        chunks: list[str] = []
        if answer:
            chunks.append(f"Short answer: {answer}")
        for item in results:
            if not isinstance(item, dict):
                continue
            title = item.get("title", "Untitled")
            url = item.get("url", "")
            content = item.get("content", "")
            chunks.append(f"- {title}\n  URL: {url}\n  Snippet: {content}")
        if chunks:
            return "\n".join(chunks)

    if isinstance(search_result, list):
        chunks = []
        for item in search_result:
            if isinstance(item, dict):
                title = item.get("title", "Untitled")
                url = item.get("url", "")
                content = item.get("content", "")
                chunks.append(f"- {title}\n  URL: {url}\n  Snippet: {content}")
            else:
                chunks.append(str(item))
        if chunks:
            return "\n".join(chunks)

    return json.dumps(search_result, ensure_ascii=True, default=str)


def build_basic_chatbot_node(
    llm: BaseChatModel,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    web_search_tool: BaseTool | None = None,
):
    def chatbot_node(state: ChatState) -> dict[str, Any]:
        base_messages = list(state["messages"])
        latest_prompt = _latest_user_prompt(base_messages)
        live_search_context = ""

        if web_search_tool and latest_prompt and _needs_web_search(latest_prompt):
            try:
                search_result = web_search_tool.invoke({"query": latest_prompt})
                formatted = _format_tavily_result(search_result)
                live_search_context = (
                    "Live web search results fetched from Tavily for this query:\n"
                    f"{latest_prompt}\n\n{formatted}"
                )
            except Exception as exc:
                live_search_context = (
                    "Live web search was attempted but failed. "
                    f"Error: {type(exc).__name__}: {exc}"
                )

        messages = [SystemMessage(content=system_prompt)]
        if live_search_context:
            messages.append(SystemMessage(content=live_search_context))
        messages.extend(base_messages)
        response = llm.invoke(messages)
        return {"messages": [response]}

    return chatbot_node
