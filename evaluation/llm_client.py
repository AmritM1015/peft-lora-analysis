import requests
import os
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("LM_STUDIO_URL", "http://localhost:1234")
CHAT_URL = f"{BASE_URL.rstrip('/')}/v1/chat/completions"

CHAT_MODEL = os.getenv("CHAT_MODEL", "deepseek/deepseek-r1-0528-qwen3-8b")

class LLMClient:
    def __init__(
            self,
            model: str = CHAT_MODEL,
            base_url: str = BASE_URL
    ):
        self.model = model
        self.chat_url = f"{base_url.rstrip('/')}/v1/chat/completions"
    def generate(
            self,
            prompt:str,
            system_prompt:str|None = None,
            temperature: float = 0.0
    ):
        messages = []

        if system_prompt:
            messages.append({
                "role" : "system",
                "content" : system_prompt
            })
        messages.append({
            "role":"user",
            "content": prompt,
        })

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature
        }

        response = requests.post(
            self.chat_url,
            json=payload,
            timeout=900,
        )
        if not response.ok:
            raise RuntimeError(
                f"LM Studio request failed with status "
                f"{response.status_code}: {response.text}"
            )

        return response.json()["choices"][0]["message"]["content"]