from pathlib import Path

from src.vector_store import CourseVectorStore


PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_DIR = PROJECT_DIR / "chroma_db"


def print_results(question, results):
    print("\n" + "=" * 70)
    print("QUESTION")
    print(question)
    print("=" * 70)

    for rank, result in enumerate(results, start=1):
        metadata = result["metadata"]

        print(f"\nResult {rank}")
        print(f"Distance: {result['distance']:.4f}")
        print(f"Course: {metadata['course']}")
        print(f"Source: {metadata['source']}")

        if "page" in metadata:
            print(f"Page: {metadata['page']}")

        if "paragraph" in metadata:
            print(
                f"Paragraph: {metadata['paragraph']}"
            )

        if "row" in metadata:
            print(f"CSV row: {metadata['row']}")

        print("Text:")
        print(result["text"])


def main():
    vector_store = CourseVectorStore(
        DATABASE_DIR
    )

    print(
        "Knowledge-base size:",
        vector_store.count(),
    )

    assert vector_store.count() == 11

    tests = [
        {
            "question":
                "How does a TCP connection begin?",
            "expected_course": "course_1",
            "expected_source":
                "networking_basics.pdf",
        },
        {
            "question":
                "What uniquely identifies a row "
                "in a database table?",
            "expected_course": "course_2",
            "expected_source":
                "database_fundamentals.docx",
        },
        {
            "question":
                "What is overfitting in machine learning?",
            "expected_course": "course_3",
            "expected_source":
                "machine_learning.txt",
        },
    ]

    for test in tests:
        results = vector_store.search(
            query=test["question"],
            top_k=3,
        )

        assert results, (
            "Retriever returned no results."
        )

        print_results(
            test["question"],
            results,
        )

        top_result = results[0]

        assert (
            top_result["metadata"]["course"]
            == test["expected_course"]
        ), (
            "Top result came from the wrong course."
        )

        assert (
            top_result["metadata"]["source"]
            == test["expected_source"]
        ), (
            "Top result came from the wrong source."
        )

    print("\n" + "=" * 70)
    print(
        "All semantic retrieval checks "
        "passed successfully."
    )
    print("=" * 70)


if __name__ == "__main__":
    main()