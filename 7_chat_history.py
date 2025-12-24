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
with open("embeddings.pkl", "rb") as f:
    data = pickle.load(f)

chunks = data["chunks"]
embeddings = data["embeddings"]
chat_history = []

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
    

    context = "\n\n".join(retrieve(question))
    # print("RETRIEVED CHUNKS:", chunks)
    messages = [
        {
            "role": "system",
            "content": (
            "You have two sources:\n"
            "1. Conversation history\n"
            "2. Document context\n\n"
            "If the question is about the conversation itself, answer using chat history.\n"
            "If the question is about the document, answer strictly using the context.\n"
            "If the answer is in neither, say 'Not found'."
            )
        },*chat_history[-6:], 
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

    answer = r.json()["message"]["content"]

    # Append to memory **after getting the answer**
    chat_history.append({"role": "user", "content": f"User asked: {question}"})
    chat_history.append({"role": "assistant", "content": answer})

    return {"answer": answer}

