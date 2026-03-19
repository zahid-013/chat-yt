import os
from typing import Optional

from dotenv import load_dotenv
import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from rag import create_index, get_chunks, retrieve

load_dotenv()


def _build_generator() -> Optional[ChatHuggingFace]:
    # Keep generation optional for simpler deployments.
    if not (os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")):
        return None

    llm = HuggingFaceEndpoint(
        repo_id=os.getenv("HF_REPO_ID", "meta-llama/Llama-3.3-70B-Instruct"),
        task="text-generation",
        temperature=0.3,
        max_new_tokens=256,
    )
    return ChatHuggingFace(llm=llm)


generator = _build_generator()
parser = StrOutputParser()
prompt = PromptTemplate(
    template=(
        "You are a helpful assistant. Answer only from context. "
        "If context is insufficient, say it is not available in the provided context.\n\n"
        "{context}\n\nQuestion: {question}"
    ),
    input_variables=["context", "question"],
)


def _generate_response(query: str, context: str) -> str:
    if not context.strip():
        return "This information is not available in the provided context."

    if generator is None:
        return context

    chain = prompt | generator | parser
    return chain.invoke({"context": context, "question": query})


def _init_state() -> None:
    if "chunks" not in st.session_state:
        st.session_state.chunks = []
    if "index" not in st.session_state:
        st.session_state.index = None
    if "active_video" not in st.session_state:
        st.session_state.active_video = ""


def main() -> None:
    st.set_page_config(page_title="YT RAG Chat", page_icon="YT", layout="centered")
    st.title("YouTube RAG Chat")
    st.caption("Build transcript index and ask questions from video context.")

    _init_state()

    video_url = st.text_input("YouTube URL or video ID", value=st.session_state.active_video)

    if st.button("Build Index", type="primary"):
        if not video_url.strip():
            st.error("Please enter a valid YouTube URL or video ID.")
        else:
            with st.spinner("Fetching transcript and building vector index..."):
                try:
                    chunks = get_chunks(video_url)
                    index, _ = create_index(chunks)
                    st.session_state.chunks = chunks
                    st.session_state.index = index
                    st.session_state.active_video = video_url.strip()
                    st.success(f"Index created with {len(chunks)} chunks.")
                except Exception as exc:
                    st.error(str(exc))

    query = st.text_input("Your question")
    ask_clicked = st.button("Ask")

    if ask_clicked:
        if st.session_state.index is None:
            st.warning("Build index first.")
        elif not query.strip():
            st.warning("Enter a question.")
        else:
            with st.spinner("Retrieving answer..."):
                context = retrieve(query, st.session_state.chunks, st.session_state.index)
                answer = _generate_response(query, context)

            st.subheader("Answer")
            st.write(answer)

            with st.expander("Show Retrieved Context"):
                st.write(context)


if __name__ == "__main__":
    main()