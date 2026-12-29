
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

PROVIDERS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key": "GEMINI_API_KEY",
        "model": "gemini-3.5-flash",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1/",
        "key": "GROQ_API_KEY",
        "model": "openai/gpt-oss-20b",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1/",
        "key": None,
        "model": "qwen2.5:0.5b",
    },
}

def main():
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider}")

    config = PROVIDERS[provider]
    api_key = os.getenv(config["key"]) if config["key"] else "ollama"

    if provider != "ollama" and not api_key:
        raise ValueError(f"Missing API key: {config['key']}")

    client = OpenAI(
        base_url=config["base_url"],
        api_key=api_key,
    )

    response = client.chat.completions.create(
        model=config["model"],
        messages=[
            {"role": "user", "content": "Say hello in Egyptian Arabic and English."}
        ],
    )

    print(f"Provider: {provider}")
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
