import os
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from pydantic import BaseModel

from rag import create_index, get_chunks, retrieve

load_dotenv()

app = FastAPI()


class BuildRequest(BaseModel):
    video_url: str


class ChatResponse(BaseModel):
    response: str
    context: str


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

chunks = []
index = None


def _generate_response(query: str, context: str) -> str:
    if not context.strip():
        return "This information is not available in the provided context."

    if generator is None:
        return context

    chain = prompt | generator | parser
    return chain.invoke({"context": context, "question": query})

@app.get("/")
def home():
    return {
        "message": "YT RAG Chatbot Running",
        "status": "ready",
        "index_built": index is not None,
    }


@app.post("/build")
def build_index(body: BuildRequest):
    global chunks, index

    try:
        chunks = get_chunks(body.video_url)
        index, _ = create_index(chunks)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"message": "Index created", "chunks": len(chunks)}

@app.get("/chat")
def chat(query: str) -> ChatResponse:
    if index is None:
        raise HTTPException(status_code=400, detail="Index not built. Call /build first.")

    context = retrieve(query, chunks, index)
    response = _generate_response(query, context)
    return ChatResponse(response=response, context=context)