from ingestion.embeddings import EmbeddingClient
from qdrant import QdrantVectorStore


class Retriever:
    def __init__(self, embedding_client: EmbeddingClient, vector_store: QdrantVectorStore):
        self.embedding_client = embedding_client
        self.vector_store = vector_store

    def retrieve (self,query:str,k:int=5, document_id: str| None = None) -> list[dict]:
        query_embedding = self.embedding_client.embed(query)
        return self.vector_store.search(query_embedding=query_embedding,
                                        k=k, document_id=document_id)

    # Remove content that isn't helpful
    @staticmethod
    def filter_results(results: list[dict]) -> list[dict]:
        exercise_markers = [
            "Research ideas:",
            "Experiment with it.",
            "Observe and analyze",
        ]

        filtered = []

        for result in results:
            text = result.get("text", "")

            if any(marker in text for marker in exercise_markers):
                continue

            filtered.append(result)
        return filtered


    @staticmethod
    def build_context(results: list[dict]) -> str:
        context_parts = []

        for index, result in enumerate(results, start=1):
            context_parts.append(
                f"[Source {index}]\n"
                f"Title: {result.get('title', 'Unknown')}\n"
                f"Text: {result.get('text', '')}"
            )

        return "\n\n".join(context_parts)