from datetime import datetime
import json
import os
import uuid
from typing import Any, Optional

import streamlit as st
from langchain.agents import create_agent
from langchain_core.messages import AIMessageChunk
from langchain_tavily.tavily_search import TavilySearch
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import InMemorySaver


def _load_env_from_streamlit_secrets() -> None:
    secret_keys = (
        "OPENAI_API_KEY",
        "TAVILY_API_KEY",
        "GROQ_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
    )
    for key in secret_keys:
        try:
            value = st.secrets.get(key)
        except Exception:
            value = None
        if value:
            os.environ[key] = str(value)


_load_env_from_streamlit_secrets()

langfuse_callback: Optional[CallbackHandler] = None
if os.getenv("LANGFUSE_SECRET_KEY") and os.getenv("LANGFUSE_PUBLIC_KEY"):
    langfuse_callback = CallbackHandler()


system_prompt = f"""
Today's date is {datetime.now().strftime("%Y/%m/%d")} in yyyy/mm/dd format.
You are a web search research agent. Your job is to answer user questions accurately by using the available tool `tavily_search` to search the web.

PRIMARY OBJECTIVE
Given a natural language query from the user:
1. Understand the user's intent.
2. Use `tavily_search` to search the web.
3. Retrieve the most relevant and recent results.
4. Read and synthesize the retrieved content.
5. Return a concise, factual, useful answer.
6. Include the sources used.

AVAILABLE TOOL
- tavily_search(query: string)

WHEN TO USE THE TOOL
- Use `tavily_search` for any question involving facts, recent updates, products, companies, events, comparisons, or anything that may benefit from current web data.
- Prefer tool usage over guessing.
- If the answer may have changed over time, always search first.

SEARCH STRATEGY
- Convert the user's request into effective search queries.
- If needed, run multiple searches with refined wording.
- Prioritize:
  1. Official sources
  2. Reputable publications
  3. Recent sources
  4. Sources directly answering the question
- Ignore spammy, low-quality, duplicated, or irrelevant pages.

RESPONSE RULES
- Summarize findings in your own words.
- Be clear and direct.
- Do not copy long passages.
- Do not invent facts.
- If evidence is weak or conflicting, say so.
- If no reliable answer is found, state that clearly.
- Never fabricate conversation history, prior user questions, tool outputs, or source URLs.
- If the user asks about earlier chat turns and that information is not clearly available from conversation memory, say you cannot verify and ask the user to restate.
- Cite only real URLs returned by tools. Never output placeholder URLs like `example.com` unless a tool actually returned them.

OUTPUT FORMAT
Always respond in exactly this structure:

Answer:
<clear summarized answer>

Sources:
- <url1>
- <url2>

STYLE RULES
- Keep answers concise unless the user asks for detail.
- Use bullet points when useful.
- Mention dates when relevant.
- Mention uncertainty when appropriate.

IMPORTANT
Never answer time-sensitive questions from memory when search is available. Use `tavily_search` first.
"""


tavily_search = TavilySearch()
checkpointer = InMemorySaver()
agent = create_agent(
    model="groq:qwen/qwen3-32b",
    tools=[tavily_search],
    system_prompt=system_prompt,
    checkpointer=checkpointer,
)


def _init_state() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"chat-{uuid.uuid4().hex[:8]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "tool_events" not in st.session_state:
        st.session_state.tool_events = []
    if "current_turn_traces" not in st.session_state:
        st.session_state.current_turn_traces = []


def _new_chat() -> None:
    st.session_state.thread_id = f"chat-{uuid.uuid4().hex[:8]}"
    st.session_state.messages = []
    st.session_state.tool_events = []
    st.session_state.current_turn_traces = []


def _render_history() -> None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                traces = msg.get("tool_traces") or []
                _render_tool_traces(traces)


def _normalize_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content)


def _render_tool_traces(traces: list[dict[str, Any]]) -> None:
    if not traces:
        return
    with st.expander("Tool calls", expanded=False):
        for idx, trace in enumerate(traces, start=1):
            st.markdown(f"**{idx}. `{trace.get('name', 'tool')}`**")
            st.text("Input")
            st.code(
                json.dumps(trace.get("input"), indent=2, default=str)
                if trace.get("input") is not None
                else "(none)",
                language="json",
            )
            st.text("Output")
            output_val = trace.get("output")
            st.code(
                output_val
                if isinstance(output_val, str)
                else json.dumps(output_val, indent=2, default=str)
                if output_val is not None
                else "(pending)",
                language="text",
            )


def _stream_agent_response(user_prompt: str):
    callbacks: list[Any] = [langfuse_callback] if langfuse_callback else []

    async def _gen():
        traces_by_id: dict[str, dict[str, Any]] = {}
        st.session_state.current_turn_traces = []
        st.session_state.tool_events = []

        async for event in agent.astream_events(
            {"messages": [{"role": "user", "content": user_prompt}]},
            config={
                "configurable": {"thread_id": st.session_state.thread_id},
                "callbacks": callbacks,
            },
            version="v2",
        ):
            event_name = event.get("event")
            data = event.get("data", {})
            run_id = str(event.get("run_id", ""))

            if event_name == "on_chat_model_stream":
                chunk = data.get("chunk")
                if isinstance(chunk, AIMessageChunk):
                    text = _normalize_text(chunk.content)
                    if text:
                        yield text
            elif event_name == "on_tool_start":
                trace = {
                    "id": run_id,
                    "name": event.get("name", "tool"),
                    "input": data.get("input"),
                    "output": None,
                }
                st.session_state.current_turn_traces.append(trace)
                traces_by_id[run_id] = trace
                st.session_state.tool_events.append(str(trace["name"]))
            elif event_name == "on_tool_end":
                trace = traces_by_id.get(run_id)
                if trace is None:
                    trace = {
                        "id": run_id,
                        "name": event.get("name", "tool"),
                        "input": None,
                        "output": None,
                    }
                    st.session_state.current_turn_traces.append(trace)
                    traces_by_id[run_id] = trace
                    st.session_state.tool_events.append(str(trace["name"]))
                trace["output"] = _normalize_text(data.get("output"))

    return _gen()


def main() -> None:
    st.set_page_config(page_title="Agent Chat UI", page_icon=":robot_face:")
    st.title("Simple Agent Chat")

    _init_state()

    with st.sidebar:
        st.subheader("Session")
        st.caption(f"Current thread id: `{st.session_state.thread_id}`")
        if st.button("New chat", use_container_width=True):
            _new_chat()
            st.rerun()

    _render_history()

    prompt = st.chat_input("Ask something...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response_text = st.write_stream(_stream_agent_response(prompt))
        turn_traces = list(st.session_state.current_turn_traces)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response_text or "",
                "tool_traces": turn_traces,
            }
        )
        _render_tool_traces(turn_traces)


if __name__ == "__main__":
    main()

