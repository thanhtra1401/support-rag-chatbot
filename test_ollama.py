import requests

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "qwen3:4b",
        "prompt": "Xin chào, hãy giới thiệu bản thân.",
        "stream": False
    }
)

print(response.text)