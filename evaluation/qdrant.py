import os
from typing import Any
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
import uuid
load_dotenv()

class QdrantVectorStore:
    def __init__(self,
                 collection_name: str = "course_material",
                 url: str | None = None,
                 path: str | None = None
                 ):
        self.collection_name = collection_name

        qdrant_url = url or os.getenv("QDRANT_URL")

        if qdrant_url:
            self.client = QdrantClient(url=qdrant_url)
        else:
            storage_path = path or os.getenv(
                "QDRANT_PATH",
                "data/vectorstore/qdrant"
            )

            self.client = QdrantClient(path=storage_path)

    def collection_exists(self) -> bool:
        return self.client.collection_exists(
            collection_name = self.collection_name
        )
    def create_collection(
                self,
                vector_size: int, 
                recreate: bool = False
            ) -> None:
        if self.collection_exists():
            if not recreate:
                return
            self.delete_collection()
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config = models.VectorParams(
                size= vector_size,
                distance=models.Distance.COSINE,
            ),
        )
    def delete_collection(self) -> None:
        if self.collection_exists():
            self.client.delete_collection(
                collection_name=self.collection_name
            )
    def upsert(
            self,
            embedded_chunks: list[dict[str, Any]],
            batch_size: int = 100
    ) -> None:
        if not embedded_chunks:
            raise ValueError("No embedded chunks provided.")
        for start in range(0, len(embedded_chunks),batch_size):
            batch = embedded_chunks[start:start+batch_size]

            points = []

            for item in batch:
                if "embedding" not in item:
                    raise ValueError(
                        f"Chunk {item.get('chunk_id')} has no embedding."
                    )
                chunk_id = item.get("chunk_id")

                if chunk_id is None:
                    raise ValueError(
                        "Everu embedded chunk must contain chunk_id"
                    )
                point_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        chunk_id
                    )
                )

                payload = {
                    key:value for key,value in item.items()
                    if key != "embedding"
                }
                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector=item["embedding"],
                        payload=payload
                    )
                )
            self.client.upsert(
                collection_name = self.collection_name,
                points=points,
                wait=True
            )
    def count(self) -> int:
        result = self.client.count(
            collection_name=self.collection_name,
            exact=True,
        )
        return result.count

    def get_document_chunks(self,document_id:str) -> list[dict[str,Any]]:
        records = []
        offset = None

        while True:
            points,offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(
                                value=document_id
                            )
                        )
                    ]
                ),
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            records.extend(
                {
                    "id" : point.id,
                    **(point.payload or {}),
                }
                for point in points
            )
            if offset is None:
                break
        return sorted(records,key=lambda item: item.get("chunk_index",0),)
        

    def search(
            self,
            query_embedding: list[float],
            k: int = 5,
            document_id: str | None = None,
    ) -> list[dict[str, Any]]:

        query_filter = None

        if document_id is not None:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(
                            value=document_id
                        ),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            query_filter=query_filter,
            limit=k,
            with_payload=True,
        )

        return [
            {
                "id": point.id,
                "score": float(point.score),
                **(point.payload or {}),
            }
            for point in response.points
        ]

            
            