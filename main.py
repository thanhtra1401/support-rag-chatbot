from fastapi import FastAPI
from pydantic import BaseModel
from rag_service import retrieve_context
import requests

app = FastAPI()

class ChatRequest(BaseModel):
    question: str

@app.post("/chat")
def chat(req: ChatRequest):

    context = retrieve_context(
        req.question
    )

    prompt = f"""
You are Samsung Support Assistant.

Answer ONLY using the provided context.

If the answer is not in the context,
say: I don't know.

Context:
{context}

Question:
{req.question}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model":"qwen3:4b",
            "prompt":prompt,
            "stream":False
        }
    )

    return response.json()