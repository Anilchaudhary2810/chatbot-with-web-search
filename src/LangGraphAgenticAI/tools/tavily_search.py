from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper


def get_tavily_search_tool(api_key: str, max_results: int = 5) -> TavilySearchResults:
    api_wrapper = TavilySearchAPIWrapper(tavily_api_key=api_key)
    return TavilySearchResults(
        api_wrapper=api_wrapper,
        max_results=max_results,
        include_answer=True,
    )
