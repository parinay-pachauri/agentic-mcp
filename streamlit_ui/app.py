import os
import json

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Agentic MCP Stock Demo", layout="wide")

ORCH_URL = os.getenv("ORCHESTRATOR_URL", "http://localhost:8000")

st.title("Agentic AI (LangGraph) + MCP (FastMCP 2.0) — Stock Demo")

with st.sidebar:
    st.header("Endpoints")
    st.write("Orchestrator:", ORCH_URL)
    st.caption("Make sure MCP servers + agents + orchestrator are running.")

prompt = st.text_area(
    "Prompt",
    value="Get AAPL quote and store it in MongoDB. Return the inserted_id.",
    height=120,
)

if "shared" not in st.session_state:
    st.session_state.shared = {}

col1, col2 = st.columns([1, 1])

with col1:
    if st.button("Send", type="primary"):
        payload = {"message": prompt, "shared": st.session_state.shared}
        with st.spinner("Calling orchestrator..."):
            try:
                r = httpx.post(f"{ORCH_URL}/invoke", json=payload, timeout=120)
                r.raise_for_status()
                data = r.json()
                st.session_state.shared = data.get("shared", {})

                st.subheader("Response")
                st.write(data.get("response", ""))

                st.subheader("Plan (router output)")
                st.json(data.get("plan", {}))

            except Exception as e:
                st.error(f"Error calling orchestrator: {e}")

with col2:
    st.subheader("Shared State")
    st.json(st.session_state.shared)

st.divider()

st.caption(
    "Tip: Watch terminal logs for sequencing (tool discovery, tool calls, A2A handoff, payloads)."
)
