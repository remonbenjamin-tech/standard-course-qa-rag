from pathlib import Path

from src.rag_pipeline import CourseRAG


PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_DIR = PROJECT_DIR / "chroma_db"

FALLBACK = (
    "I could not find enough information "
    "in the course materials."
)


def display_result(result):
    print("\n" + "=" * 70)
    print("QUESTION")
    print(result["question"])

    print("\nANSWER")
    print(result["answer"])

    print("\nSOURCES")

    if not result["sources"]:
        print("No sufficiently relevant sources found.")

    for index, source in enumerate(
        result["sources"],
        start=1,
    ):
        print(f"\nSource {index}")
        print(source["citation"])
        print(f"Distance: {source['distance']:.4f}")
        print(source["text"])


def main():
    rag = CourseRAG(DATABASE_DIR)

    # 1. Networking question
    tcp_result = rag.ask(
        question="How does a TCP connection begin?",
        course="course_1",
        top_k=3,
    )

    display_result(tcp_result)

    assert tcp_result["sources"]

    assert any(
        "networking_basics.pdf" in source["citation"]
        and "page 1" in source["citation"]
        for source in tcp_result["sources"]
    )

    # 2. Database question
    database_result = rag.ask(
        question=(
            "What uniquely identifies each row "
            "in a database table?"
        ),
        course="course_2",
        top_k=3,
    )

    display_result(database_result)

    assert database_result["sources"]

    assert any(
        "database_fundamentals.docx"
        in source["citation"]
        for source in database_result["sources"]
    )

    # 3. Machine-learning question
    ml_result = rag.ask(
        question="What is overfitting in machine learning?",
        course="course_3",
        top_k=3,
    )

    display_result(ml_result)

    assert ml_result["sources"]

    assert any(
        "machine_learning.txt" in source["citation"]
        for source in ml_result["sources"]
    )

    # 4. Unsupported question
    unsupported_result = rag.ask(
        question="What is the capital of France?",
        course="all",
        top_k=3,
    )

    display_result(unsupported_result)

    assert unsupported_result["answer"] == FALLBACK, (
        "Unsupported question was not refused. "
        f"Answer: {unsupported_result['answer']}"
    )

    print("\n" + "=" * 70)
    print("All end-to-end RAG checks passed successfully.")
    print("=" * 70)


if __name__ == "__main__":
    main()