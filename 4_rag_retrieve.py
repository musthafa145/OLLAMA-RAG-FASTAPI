import requests

with open("docs/fz_TN_Insurance.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Better chunking: fixed-size blocks
chunk_size = 500
chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def retrieve(query, chunks, k=4):
    query_words = set(query.lower().split())
    scored = []

    for chunk in chunks:
        score = sum(1 for w in query_words if w in chunk.lower())
        if score > 0:
            scored.append((score, chunk))

    scored.sort(reverse=True, key=lambda x: x[0])
    return [c[1] for c in scored[:k]]

def chat(question):
    context = "\n\n".join(retrieve(question, chunks))

    messages = [
        {
            "role": "system",
            "content": (
                "Answer strictly from the context below. "
                "If the answer is not present, say 'Not found in document'."
            )
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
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
