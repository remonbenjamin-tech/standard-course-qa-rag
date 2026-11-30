from pathlib import Path

from src.chunking import chunk_records
from src.loaders import load_all_courses
from src.vector_store import CourseVectorStore


PROJECT_DIR = Path(__file__).resolve().parent

COURSES_DIR = PROJECT_DIR / "courses"

DATABASE_DIR = PROJECT_DIR / "chroma_db"


def main():
    print("Loading course materials...")

    records = load_all_courses(
        COURSES_DIR
    )

    print(
        f"\nExtracted records: {len(records)}"
    )

    chunks = chunk_records(
        records,
        chunk_size=120,
        overlap=30,
    )

    print(
        f"Generated chunks: {len(chunks)}"
    )

    vector_store = CourseVectorStore(
        DATABASE_DIR
    )

    vector_store.add_chunks(chunks)

    print(
        "\nKnowledge-base size:",
        vector_store.count(),
    )

    print(
        "\nKnowledge base created successfully."
    )


if __name__ == "__main__":
    main()