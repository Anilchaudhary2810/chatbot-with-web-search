from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.LangGraphAgenticAI.Nodes.basic_chatbot_node import build_basic_chatbot_node
from src.LangGraphAgenticAI.state.chat_state import ChatState


def build_basic_chatbot_graph(llm: BaseChatModel, tools: list[Any] | None = None) -> Any:
    tools = tools or []
    web_search_tool = next((tool for tool in tools if isinstance(tool, BaseTool)), None)

    graph_builder = StateGraph(ChatState)
    graph_builder.add_node("chatbot", build_basic_chatbot_node(llm=llm, web_search_tool=web_search_tool))

    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_edge("chatbot", END)

    return graph_builder.compile(checkpointer=MemorySaver())
