from pathlib import Path

from src.generator import (
    CourseAnswerGenerator,
    FALLBACK,
)
from src.vector_store import CourseVectorStore


MAX_DISTANCE = 0.65


class CourseRAG:
    def __init__(
        self,
        database_path: Path,
    ):
        self.vector_store = CourseVectorStore(
            database_path
        )

        self.generator = CourseAnswerGenerator()

    @staticmethod
    def format_source(
        result: dict,
    ) -> str:
        metadata = result["metadata"]

        parts = [
            metadata["course"],
            metadata["source"],
        ]

        if "page" in metadata:
            parts.append(
                f"page {metadata['page']}"
            )

        if "paragraph" in metadata:
            parts.append(
                f"paragraph {metadata['paragraph']}"
            )

        if "row" in metadata:
            parts.append(
                f"row {metadata['row']}"
            )

        return " | ".join(parts)

    def ask(
        self,
        question: str,
        course: str = "all",
        top_k: int = 4,
    ) -> dict:
        question = question.strip()

        if not question:
            return {
                "question": question,
                "answer": "Please enter a question.",
                "sources": [],
            }

        retrieved = self.vector_store.search(
            query=question,
            top_k=top_k,
            course=course,
        )

        # ChromaDB uses cosine distance.
        # Lower distance means a stronger semantic match.
        relevant = [
            result
            for result in retrieved
            if result["distance"] <= MAX_DISTANCE
        ]

        print(
            f"Retrieved: {len(retrieved)} | "
            f"Relevant: {len(relevant)} | "
            f"Threshold: {MAX_DISTANCE}"
        )

        # Do not call the LLM when retrieval is weak.
        if not relevant:
            return {
                "question": question,
                "answer": FALLBACK,
                "sources": [],
            }

        answer = self.generator.generate(
            question,
            relevant,
        )

        sources = []

        for result in relevant:
            sources.append(
                {
                    "citation":
                        self.format_source(result),
                    "text": result["text"],
                    "distance":
                        float(result["distance"]),
                }
            )

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
        }