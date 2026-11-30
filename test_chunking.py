from pathlib import Path

from src.chunking import chunk_records, chunk_text
from src.loaders import load_all_courses


PROJECT_DIR = Path(__file__).resolve().parent
COURSES_DIR = PROJECT_DIR / "courses"


def main():
    # Controlled test to prove that overlap works.
    example = " ".join(
        f"word{i}"
        for i in range(1, 21)
    )

    example_chunks = chunk_text(
        example,
        chunk_size=10,
        overlap=3,
    )

    print("=" * 70)
    print("OVERLAP TEST")
    print("=" * 70)

    for index, chunk in enumerate(
        example_chunks,
        start=1,
    ):
        print(f"Chunk {index}: {chunk}")

    assert len(example_chunks) == 3

    # Last 3 words of chunk 1 should be
    # the first 3 words of chunk 2.
    assert (
        example_chunks[0].split()[-3:]
        == example_chunks[1].split()[:3]
    )

    records = load_all_courses(COURSES_DIR)

    chunks = chunk_records(
        records,
        chunk_size=120,
        overlap=30,
    )

    print("\n" + "=" * 70)
    print("COURSE CHUNK SUMMARY")
    print("=" * 70)

    print(f"Loaded records: {len(records)}")
    print(f"Generated chunks: {len(chunks)}")

    assert chunks, "No chunks were generated."

    required_metadata = {
        "course",
        "source",
        "file_type",
        "text",
        "chunk",
        "chunk_id",
    }

    for chunk in chunks:
        missing = (
            required_metadata
            - set(chunk.keys())
        )

        assert not missing, (
            f"Chunk missing metadata: {missing}"
        )

    print("\nFIRST FIVE CHUNKS")
    print("=" * 70)

    for chunk in chunks[:5]:
        print("\nChunk ID:", chunk["chunk_id"])
        print("Course:", chunk["course"])
        print("Source:", chunk["source"])

        if "page" in chunk:
            print("Page:", chunk["page"])

        if "paragraph" in chunk:
            print(
                "Paragraph:",
                chunk["paragraph"],
            )

        if "row" in chunk:
            print("CSV row:", chunk["row"])

        print("Text:", chunk["text"][:200])

    print("\n" + "=" * 70)
    print("All chunking checks passed successfully.")
    print("=" * 70)


if __name__ == "__main__":
    main()