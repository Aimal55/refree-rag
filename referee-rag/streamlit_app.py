"""Small local Streamlit interface for referee-rag."""

from __future__ import annotations

import os

import streamlit as st

from referee_rag.config import load_config
from referee_rag.pipeline import ROOT, _default_generator, _default_retriever, run_pipeline

os.environ["QDRANT_LOCAL_PATH"] = str(ROOT / "data" / "qdrant_local_dev")
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"
os.environ["LANGSMITH_PROJECT"] = "referee-rag"
os.environ["LANGSMITH_AGENT_ID"] = "fifa-rag"
os.environ["LANGSMITH_AGENT_ENVIRONMENT"] = "local"

st.set_page_config(page_title="Referee RAG", page_icon="⚽")


@st.cache_resource
def load_runtime():
    config = load_config("baseline")
    return config, _default_retriever(config), _default_generator(config)


st.title("Referee RAG")
st.caption("Ask about the Laws of the Game and related circulars.")
st.info(
    "This UI uses the baseline pipeline and the local dev index. "
    "A new, uncached question can use Gemini quota."
)

with st.form("ask_referee"):
    question = st.text_area(
        "Question",
        placeholder="Ask a question about a refereeing decision...",
        height=100,
    )
    submitted = st.form_submit_button("Ask", type="primary")

if submitted:
    if not question.strip():
        st.warning("Enter a question first.")
    else:
        config, retriever, llm = load_runtime()
        with st.spinner("Retrieving rules and preparing an answer..."):
            result = run_pipeline(
                question.strip(),
                config=config,
                retriever=retriever,
                llm=llm,
            )
        st.session_state["answer"] = result.model_dump()

answer = st.session_state.get("answer")
if answer:
    if answer["abstained"]:
        st.warning("The system abstained because it could not support a confident answer.")
    st.subheader(answer["ruling"])
    st.write(answer["explanation"])
    st.caption(
        f"Confidence: {answer['confidence']} · "
        f"Verified: {answer['verified'] if answer['verified'] is not None else 'not enabled'}"
    )

    st.subheader("Citations and retrieved chunks")
    cited_ids = set(answer["cited_chunk_ids"])
    rows = [
        {
            "cited": chunk["id"] in cited_ids,
            "id": chunk["id"],
            "source": chunk["source"],
            "clause": chunk["clause"],
            "status": chunk["status"],
            "score": chunk["score"],
        }
        for chunk in answer["retrieved_chunks"]
    ]
    if rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)
    else:
        st.write("No chunks were retrieved.")

    if answer["invalid_citation_ids"]:
        st.warning(f"Invalid citation IDs: {', '.join(answer['invalid_citation_ids'])}")

    columns = st.columns(4)
    columns[0].metric("LLM latency", f"{answer['llm_latency_ms']:.0f} ms")
    columns[1].metric("Wait", f"{answer['wait_ms']:.0f} ms")
    columns[2].metric("Tokens", answer["input_tokens"] + answer["output_tokens"])
    columns[3].metric("Cache hits", answer["cache_hits"])

    with st.expander("Pipeline trace"):
        st.dataframe(
            [step for step in answer["trace"]],
            hide_index=True,
            use_container_width=True,
        )
