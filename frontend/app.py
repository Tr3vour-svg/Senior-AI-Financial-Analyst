"""Streamlit dashboard for the Senior AI Financial Analyst.

Talks to the FastAPI backend's streaming endpoint, so answers appear token by
token. Run locally (backend on port 8000):

    streamlit run frontend/app.py
"""
import json
import os
import time
import uuid

import pandas as pd
import requests
import streamlit as st

DEFAULT_API_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Agentic 10-K Financial Analyst",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .status-box { background-color: #f0f2f6; padding: 0.5rem 1rem; border-radius: 0.5rem;
                  margin: 0.5rem 0; font-size: 0.9rem; color: #444; }
    .status-ok  { background-color: #d4edda; color: #155724; }
    .status-err { background-color: #f8d7da; color: #721c24; }
</style>
""",
    unsafe_allow_html=True,
)

EXAMPLES = {
    "📊 Risk factors": "What risk factors did Broadcom list regarding dependence on a limited number of customers?",
    "💹 Financial metrics": "What was Microsoft's total property and equipment for data centers in FY2025?",
    "🔗 Supply chain": "Map the cascading supply chain dependencies between ASML, TSMC, and NVIDIA.",
}

# --- session state ---------------------------------------------------------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("thread_id", str(uuid.uuid4()))
st.session_state.setdefault("latency_history", [])
st.session_state.setdefault("pending_query", None)


def status_html(text: str, kind: str = "") -> str:
    return f'<div class="status-box {kind}">{text}</div>'


def stream_analysis(api_url: str, query: str, thread_id: str):
    """Yield event dicts from the backend's NDJSON stream."""
    with requests.post(
        f"{api_url}/analyze/stream",
        json={"query": query, "thread_id": thread_id},
        stream=True,
        timeout=(10, 180),
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if line:
                yield json.loads(line)


# --- sidebar ---------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎛️ Controls")
    st.info(f"Session: `{st.session_state.thread_id[:8]}`")
    col1, col2 = st.columns(2)
    if col1.button("🆕 New session", use_container_width=True):
        st.session_state.update(thread_id=str(uuid.uuid4()), messages=[], latency_history=[])
        st.rerun()
    if col2.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    api_url = st.text_input("Backend URL", value=DEFAULT_API_URL).rstrip("/")
    if st.button("🔍 Test connection", use_container_width=True):
        try:
            health = requests.get(f"{api_url}/health", timeout=5).json()
            if health.get("retriever_ready"):
                st.success("Backend connected and ready.")
            else:
                st.warning(f"Backend reachable but not ready: {health.get('error')}")
        except Exception as exc:
            st.error(f"Cannot connect: {exc}")

    history = st.session_state.latency_history
    if history:
        st.markdown("---")
        st.markdown("### 📊 Performance")
        st.metric("Avg response time", f"{sum(history) / len(history):.1f}s")
        st.metric("Questions", len(history))
        if len(history) > 1:
            st.line_chart(pd.DataFrame({"Latency (s)": history}))

# --- main ------------------------------------------------------------------
st.title("💼 Senior AI Financial Analyst")
st.caption("Expert 10-K analysis: risk factors, financial metrics, supply chains and cross-company comparisons.")

with st.expander("🔍 Example questions"):
    for column, (label, question) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        if column.button(label, use_container_width=True):
            st.session_state.pending_query = question

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander(f"📚 Sources ({len(message['sources'])})"):
                for source in message["sources"]:
                    st.markdown(f"📄 `{source}`")

typed = st.chat_input("Ask about 10-K filings, risk factors, financial comparisons...")
prompt = typed or st.session_state.pop("pending_query", None)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status = st.empty()
        body = st.empty()
        answer, sources, latency, error = "", [], None, None
        started = time.time()
        try:
            for event in stream_analysis(api_url, prompt, st.session_state.thread_id):
                kind = event.get("type")
                if kind == "status":
                    status.markdown(status_html(event["content"]), unsafe_allow_html=True)
                elif kind == "token":
                    answer += event["content"]
                    body.markdown(answer + " ▌")
                elif kind == "complete":
                    meta = event.get("metadata", {})
                    sources = meta.get("sources", [])
                    latency = meta.get("latency_seconds", time.time() - started)
                elif kind == "error":
                    error = event.get("content", "Unknown error")
        except requests.exceptions.ConnectionError:
            error = f"Cannot reach the backend at {api_url}. Is it running?"
        except requests.exceptions.Timeout:
            error = "The request timed out. Try a more specific question."
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        if error and not answer:
            status.markdown(status_html(f"❌ {error}", "status-err"), unsafe_allow_html=True)
            st.session_state.messages.append({"role": "assistant", "content": f"❌ {error}"})
        else:
            body.markdown(answer)
            latency = latency if latency is not None else time.time() - started
            status.markdown(
                status_html(f"✅ Done in {latency:.1f}s · {len(sources)} sources", "status-ok"),
                unsafe_allow_html=True,
            )
            if error:
                st.warning(f"The answer may be incomplete: {error}")
            if sources:
                with st.expander(f"📚 Sources ({len(sources)})"):
                    for source in sources:
                        st.markdown(f"📄 `{source}`")
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
            st.session_state.latency_history.append(latency)

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;font-size:0.8rem'>Powered by Pinecone hybrid search · GPT-4o · FY2025 10-K filings</div>",
    unsafe_allow_html=True,
)
