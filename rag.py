import re
from typing import List, Tuple

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import TranscriptsDisabled, YouTubeTranscriptApi


def extract_video_id(url_or_id: str) -> str:
    pattern = r"(?:v=|youtu.be/)([a-zA-Z0-9_-]+)"
    match = re.search(pattern, url_or_id)
    if match:
        return match.group(1)
    return url_or_id.strip()


def get_chunks(video_url_or_id: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    video_id = extract_video_id(video_url_or_id)

    try:
        api = YouTubeTranscriptApi()
        transcript_data = api.fetch(video_id)
    except TranscriptsDisabled as exc:
        raise ValueError("No captions available for this video.") from exc
    except Exception as exc:
        raise ValueError(f"Failed to fetch transcript: {exc}") from exc

    transcript_text = " ".join(snippet.text for snippet in transcript_data)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(transcript_text)


def create_index(chunks: List[str]) -> Tuple[FAISS, object]:
    if not chunks:
        raise ValueError("Cannot build index from empty chunks.")

    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    vector_store = FAISS.from_texts(chunks, embeddings)
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    return vector_store, retriever


def retrieve(query: str, chunks: List[str], index: FAISS, k: int = 4) -> str:
    if not query:
        return ""

    if index is None:
        index, _ = create_index(chunks)

    docs = index.similarity_search(query, k=k)
    return "\n\n".join(doc.page_content for doc in docs)
