import requests

with open("docs/fz_TN_Insurance.txt", "r", encoding="utf-8") as f:
    doc_text = f.read()

# Limit text to avoid context overflow (important)
doc_text = doc_text[:12000]

messages = [
    {
        "role": "system",
        "content": (
            "You are given a document. "
            "You must ONLY use the document text. "
            "If something is not present, say 'Not found in document'. "
            "Do NOT use outside knowledge."
        )
    },
    {
        "role": "user",
        "content": (
            "Here is the document text:\n\n"
            f"{doc_text}\n\n"
            "Now give a clear summary of what this document is about."
        )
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

print(r.json()["message"]["content"])
