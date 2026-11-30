from typing import Any


DEFAULT_CHUNK_SIZE = 120
DEFAULT_CHUNK_OVERLAP = 30


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping word-based chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0:
        raise ValueError("overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError(
            "overlap must be smaller than chunk_size."
        )

    words = text.split()

    if not words:
        return []

    chunks = []

    start = 0
    step = chunk_size - overlap

    while start < len(words):
        end = min(
            start + chunk_size,
            len(words),
        )

        chunk = " ".join(words[start:end]).strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(words):
            break

        start += step

    return chunks


def chunk_record(
    record: dict[str, Any],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """
    Chunk one extracted document record while preserving metadata.
    """

    if "text" not in record:
        raise ValueError(
            "Record does not contain a text field."
        )

    text_chunks = chunk_text(
        record["text"],
        chunk_size=chunk_size,
        overlap=overlap,
    )

    chunks = []

    for chunk_number, text in enumerate(
        text_chunks,
        start=1,
    ):
        chunk = {
            key: value
            for key, value in record.items()
            if key != "text"
        }

        chunk["text"] = text
        chunk["chunk"] = chunk_number

        chunks.append(chunk)

    return chunks


def chunk_records(
    records: list[dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """
    Chunk all loaded course records.
    """

    all_chunks = []

    for record_number, record in enumerate(
        records,
        start=1,
    ):
        record_chunks = chunk_record(
            record,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for chunk in record_chunks:
            chunk["chunk_id"] = (
                f"{chunk['course']}"
                f"::{chunk['source']}"
                f"::record_{record_number}"
                f"::chunk_{chunk['chunk']}"
            )

            all_chunks.append(chunk)

    return all_chunks