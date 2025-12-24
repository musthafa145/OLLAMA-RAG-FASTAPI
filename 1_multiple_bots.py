import requests
from bots import BOTS

def chat(prompt, bot):
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen2.5:3b",
            "system": BOTS[bot],
            "prompt": prompt,
            "stream": False
        }
    )
    return r.json()["response"]

print(chat("Explain Bayes theorem with one simple example", "math_tutor"))
print(chat("What is overfitting?", "ds_mentor"))

