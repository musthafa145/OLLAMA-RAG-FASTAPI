import pickle
import requests
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load saved embeddings
with open("embeddings.pkl", "rb") as f:
    data = pickle.load(f)

chunks = data["chunks"]
embeddings = data["embeddings"]

# Load same embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

def retrieve(query, k=4):
    q_emb = embedder.encode([query])
    sims = cosine_similarity(q_emb, embeddings)[0]
    top_idx = np.argsort(sims)[-k:][::-1]
    return [chunks[i] for i in top_idx]

def chat(question):
    context = "\n\n".join(retrieve(question))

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

    return r.json()["message"]["content"]

print(chat("What type of insurance policy is this document about?"))
