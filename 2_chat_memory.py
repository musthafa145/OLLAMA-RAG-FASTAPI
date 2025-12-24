import requests
from bots import BOTS

history = []

def chat(prompt, bot):
    history.append({"role": "user", "content": prompt})

    r = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen2.5:3b",
            "messages": [
                {"role": "system", "content": BOTS[bot]},
                *history
            ],
            "stream": False
        }
    )

    reply = r.json()["message"]["content"]
    history.append({"role": "assistant", "content": reply})
    return reply

print(chat("Explain Bayes theorem simply", "math_tutor"))
print(chat("Now explain the same with numbers", "math_tutor"))
print(chat("What was the topic I asked you about earlier?", "math_tutor"))
