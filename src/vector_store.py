from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class CourseVectorStore:
    def __init__(
        self,
        database_path: Path,
        collection_name: str = "course_materials",
    ):
        self.database_path = database_path
        self.database_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        print("Loading embedding model...")

        self.embedding_model = SentenceTransformer(
             EMBEDDING_MODEL,
             device="cpu",
)

        print("Embedding model loaded.")
        print("Embedding device:", self.embedding_model.device)

        self.client = chromadb.PersistentClient(
            path=str(database_path)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": "cosine",
            },
        )

    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
    ) -> None:

        if not chunks:
            raise ValueError("No chunks supplied.")

        documents = [
            chunk["text"]
            for chunk in chunks
        ]

        ids = [
            chunk["chunk_id"]
            for chunk in chunks
        ]

        metadatas = []

        for chunk in chunks:
            metadata = {
                key: value
                for key, value in chunk.items()
                if key not in {
                    "text",
                    "chunk_id",
                }
            }

            metadatas.append(metadata)

        print(
            f"Creating embeddings for "
            f"{len(documents)} chunks..."
        )

        embeddings = self.embedding_model.encode(
            documents,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        # Upsert allows ingestion to be rerun safely.
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
        )

        print(
            f"Stored {len(documents)} chunks "
            f"in ChromaDB."
        )

    def search(
        self,
        query: str,
        top_k: int = 4,
        course: str | None = None,
    ) -> list[dict[str, Any]]:

        query = query.strip()

        if not query:
            return []

        query_embedding = self.embedding_model.encode(
            [query],
            normalize_embeddings=True,
        )[0]

        where = None

        if course and course != "all":
            where = {"course": course}

        kwargs = {
            "query_embeddings": [
                query_embedding.tolist()
            ],
            "n_results": top_k,
            "include": [
                "documents",
                "metadatas",
                "distances",
            ],
        }

        if where is not None:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        matches = []

        if not results["ids"]:
            return matches

        for index, chunk_id in enumerate(
            results["ids"][0]
        ):
            matches.append(
                {
                    "chunk_id": chunk_id,
                    "text": results["documents"][0][index],
                    "metadata":
                        results["metadatas"][0][index],
                    "distance":
                        results["distances"][0][index],
                }
            )

        return matches

    def count(self) -> int:
        return self.collection.count()