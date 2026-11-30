from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".csv", ".txt"}


def clean_text(text: str) -> str:
    """Clean extracted text while keeping readable line breaks."""
    if not text:
        return ""

    lines = [
        " ".join(line.split())
        for line in text.splitlines()
    ]

    return "\n".join(
        line for line in lines if line
    ).strip()


def load_pdf(
    file_path: Path,
    course_name: str,
) -> list[dict[str, Any]]:
    records = []

    reader = PdfReader(str(file_path))

    for page_number, page in enumerate(
        reader.pages,
        start=1,
    ):
        text = clean_text(page.extract_text() or "")

        if not text:
            continue

        records.append(
            {
                "text": text,
                "course": course_name,
                "source": file_path.name,
                "file_type": "pdf",
                "page": page_number,
            }
        )

    return records


def load_docx(
    file_path: Path,
    course_name: str,
) -> list[dict[str, Any]]:
    records = []

    document = Document(str(file_path))

    for paragraph_number, paragraph in enumerate(
        document.paragraphs,
        start=1,
    ):
        text = clean_text(paragraph.text)

        if not text:
            continue

        records.append(
            {
                "text": text,
                "course": course_name,
                "source": file_path.name,
                "file_type": "docx",
                "paragraph": paragraph_number,
            }
        )

    return records


def load_csv(
    file_path: Path,
    course_name: str,
) -> list[dict[str, Any]]:
    records = []

    dataframe = pd.read_csv(file_path)

    for row_number, row in dataframe.iterrows():
        values = [
            f"{column}: {value}"
            for column, value in row.items()
            if pd.notna(value)
        ]

        text = clean_text(" | ".join(values))

        if not text:
            continue

        records.append(
            {
                "text": text,
                "course": course_name,
                "source": file_path.name,
                "file_type": "csv",
                # +2 accounts for the header and zero-based index.
                "row": int(row_number) + 2,
            }
        )

    return records


def load_txt(
    file_path: Path,
    course_name: str,
) -> list[dict[str, Any]]:
    text = file_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    text = clean_text(text)

    if not text:
        return []

    return [
        {
            "text": text,
            "course": course_name,
            "source": file_path.name,
            "file_type": "txt",
        }
    ]


def load_file(
    file_path: Path,
    course_name: str,
) -> list[dict[str, Any]]:
    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path, course_name)

    if extension == ".docx":
        return load_docx(file_path, course_name)

    if extension == ".csv":
        return load_csv(file_path, course_name)

    if extension == ".txt":
        return load_txt(file_path, course_name)

    raise ValueError(
        f"Unsupported file type: {extension}"
    )


def load_course(
    course_directory: Path,
) -> list[dict[str, Any]]:
    if not course_directory.exists():
        raise FileNotFoundError(
            f"Course folder not found: {course_directory}"
        )

    records = []

    for file_path in sorted(course_directory.iterdir()):
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        print(
            f"Loading {course_directory.name}: "
            f"{file_path.name}"
        )

        records.extend(
            load_file(
                file_path,
                course_directory.name,
            )
        )

    return records


def load_all_courses(
    courses_directory: Path,
) -> list[dict[str, Any]]:
    if not courses_directory.exists():
        raise FileNotFoundError(
            f"Courses folder not found: {courses_directory}"
        )

    all_records = []

    course_directories = sorted(
        path
        for path in courses_directory.iterdir()
        if path.is_dir()
    )

    for course_directory in course_directories:
        course_records = load_course(
            course_directory
        )

        all_records.extend(course_records)

        print(
            f"{course_directory.name}: "
            f"{len(course_records)} extracted records"
        )

    return all_records