# Slooze Assignment - Streamlit Agent UI

Simple Streamlit interface for a single LangChain agent with:
- per-chat `thread_id` memory,
- streaming responses via `agent.astream` + `st.write_stream`,
- tool call visibility (input and output),
- "New chat" session reset.

## Repository Checklist

This repository currently contains:
- `README.md` (this file)
- setup and run instructions
- dependency list (`requirements.txt` (recommended pyproject.toml); see below)
- architecture and design trade-offs
- agent implementation in `main.py`

If your evaluator strictly requires an `agent/` folder, you can move the runtime code into `agent/` and keep `main.py` as the entrypoint wrapper.

## Setup Instructions

### 1) Prerequisites
- Python `3.12` (see `.python-version`)
- `pip`

### 2) Create virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3) Install dependencies
If you have `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 4) Configure environment variables
Create `.env` from `.env.example` and fill values:
```env
TAVILY_API_KEY=""
GROQ_API_KEY=""
```

Optional (for Langfuse tracing):
```env
LANGFUSE_PUBLIC_KEY=""
LANGFUSE_SECRET_KEY=""
```

## How To Run The Project

```bash
streamlit run main.py
```

Open the local Streamlit URL shown in terminal (usually `http://localhost:8501`).

## Dependencies Used

Core runtime:
- `streamlit` - chat UI
- `langchain` - agent creation and orchestration
- `langgraph` - checkpointer/memory support
- `langchain-tavily` - web search tool
- `python-dotenv` - `.env` loading
- `langfuse` - callback tracing (optional)
- `langchain-groq` - Groq model integration (matching current model string)

## Architecture Overview

Single-file app (`main.py`) with these parts:
- **Agent setup**: initializes one tool-enabled LangChain agent (`tavily_search`) with a strong system prompt.
- **State management** (`st.session_state`):
  - `thread_id`: reused across turns in one chat.
  - `messages`: user/assistant history for UI rendering.
  - `current_turn_traces`: tool call traces for the active turn.
- **Streaming path**:
  - UI consumes `st.write_stream(...)`.
  - backend uses `agent.astream_events(...)`.
  - text chunks stream into assistant response.
  - `on_tool_start` / `on_tool_end` events capture tool input/output.
- **UI**:
  - chat transcript,
  - sidebar with current thread + "New chat",
  - expandable tool trace view for each assistant turn.

## Design Decisions and Trade-offs

- **Single-agent only**
  - Pro: minimal complexity, easy to test.
  - Con: less extensible than a multi-agent selector.

- **Session memory via `thread_id`**
  - Pro: deterministic per-chat continuity.
  - Con: memory is session-scoped unless external persistence is added.

- **Event streaming for tool visibility**
  - Pro: enables real-time trace capture and debugging.
  - Con: slightly more complex than plain text token streaming.

- **Prompt-grounded behavior (anti-hallucination constraints)**
  - Pro: avoids fabricated sources/history.
  - Con: may respond conservatively when context is incomplete.
