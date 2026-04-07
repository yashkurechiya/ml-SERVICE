import os

import ollama

DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")


def generate_civic_description(prompt: str) -> str:
    host = os.getenv("OLLAMA_HOST")
    client = ollama.Client(host=host) if host else ollama.Client()

    try:
        response = client.generate(
            model=DEFAULT_MODEL,
            prompt=prompt,
            options={"temperature": 0.2},
        )
        return response["response"].strip()
    except Exception as exc:
        return (
            "Ollama is unavailable or the model is not loaded. "
            f"Fallback analysis: {prompt}\n\nError: {exc}"
        )
