import requests
import json
from typing import List
from src.config import OLLAMA_URL

class OllamaGenerator:
    def __init__(self, model: str = "llama3", url: str = OLLAMA_URL):
        self.model = model
        self.url = url.rstrip("/") + "/api/generate"

    def generate(self, question: str, context_docs: List[str]) -> str:
        context = "\n\n".join(context_docs)
        prompt = f"""You are a helpful assistant.
Use the following context to answer the question.

Context:
{context}

Question: {question}
Answer:"""

        payload = {"model": self.model, "prompt": prompt}
        response = requests.post(self.url, json=payload, stream=True)

        if response.status_code != 200:
            raise RuntimeError(f"Ollama error {response.status_code}: {response.text}")

        answer = ""
        for line in response.iter_lines():
            if not line:
                continue
            data = json.loads(line.decode("utf-8"))
            if "response" in data:
                answer += data["response"]
        return answer.strip()
