import requests
import os
from typing import List, Optional
from dotenv import load_dotenv


load_dotenv()

class EmbeddingClient:
    def __init__(self):
        base_url = os.getenv("LM_STUDIO_URL", "http://192.168.68.116:1234")
        self.url = f"{base_url.rstrip('/')}/v1/embeddings"
        self.model = os.getenv("EMBEDDING_MODEL")

        if not base_url:
            raise RuntimeError("LM_STUDIO_URL not set in environment.")
        if not self.model:
            raise RuntimeError("EMBEDDING_MODEL not set in environment.")

    def embed(self,text:str) -> list[float]:
        return self.embed_batch([text])[0]
    def embed_batch(self, texts:  list[str]) -> list[list[float]]:
        payload = {
            "model":self.model,
            "input":texts,
        }
        try:
            response = requests.post(
                self.url,
                json=payload,
                timeout=120,
            )
            response.raise_for_status()

        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                f"Could not connect to LM Studio at {self.url}. "
                f"Make sure the server is running and {self.model} is loaded."
            )

        except requests.exceptions.Timeout:
            raise RuntimeError(
                "Embedding request timed out. Reduce the batch size."
            )

        except requests.exceptions.RequestException as e:
            raise RuntimeError(
                f"Embedding request failed: {e}\n"
                f"Response: {getattr(e.response, 'text', '')}"
            )

        data = response.json()

        if "data" not in data or not isinstance(data["data"], list):
            raise RuntimeError(
                f"Invalid embedding response format:\n{data}"
            )

        sorted_results = sorted(
            data["data"],
            key=lambda item: item.get("index", 0),
        )

        embeddings = [
            item["embedding"]
            for item in sorted_results
        ]

        if len(embeddings) != len(texts):
            raise RuntimeError(
                f"Expected {len(texts)} embeddings, "
                f"but received {len(embeddings)}."
            )

        return embeddings     