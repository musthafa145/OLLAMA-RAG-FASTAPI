from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import requests
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI()
class ChatRequest(BaseModel):
    question: str

# Load embeddings
with open("multi_embeddings.pkl", "rb") as f:
    data = pickle.load(f)

chunks = data["chunks"]
embeddings = data["embeddings"]

# Embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

def retrieve(query, k=4):
    q_emb = embedder.encode([query])
    sims = cosine_similarity(q_emb, embeddings)[0]
    top_idx = np.argsort(sims)[-k:][::-1]
    return [chunks[i] for i in top_idx]

@app.post("/chat")
def chat(payload: ChatRequest):
    question = payload.question

    retrieved = retrieve(question)
 
    context = "\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}"
        for c in retrieved
        )
    # print("RETRIEVED CHUNKS:", chunks)
    messages = [
        {
            "role": "system",
            "content": "Answer strictly using the context below. If not present, say 'Not found in document'."
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}"
        }
    ]

    r = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen2.5:3b",
            "messages": messages,
            "stream": False,
            "temperature": 0
        }
    )

    return {"answer": r.json()["message"]["content"]}
