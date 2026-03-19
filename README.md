# Agentic Chatbot (LangGraph + Groq + Tavily Web Search)

A Streamlit chatbot following a LangGraph project structure.

## Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Start the app:

```bash
streamlit run app.py
```

3. In the sidebar:
- Select `Groq`
- Choose a model
- Paste your Groq API key (`GROQ_API_KEY`)
- Paste your Tavily API key (`TAVILY_API_KEY`) to enable web search

## Optional Environment Variables

You can also set keys as environment variables:

```bash
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
```

## Notes

- Chat flow uses LangGraph with tool routing:
  `State -> Chatbot Node -> (Tools if needed) -> Chatbot Node -> End`.
- Memory is kept per model in Streamlit session state using a LangGraph in-memory checkpointer.
- For prompts asking for latest/current/recent information, the assistant is instructed to call Tavily search tool first (when Tavily key is available).
